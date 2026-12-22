"""Reading ``.safetensors`` checkpoints into ordinary CPU memory.

safetensors' default ("mmap") torch loader maps the whole file copy-on-write
twice for a moment: its own map, then ``torch.UntypedStorage.from_file(shared=
False)``. On Windows each copy-on-write view charges the system commit for the
whole file, so the 18.6 GiB transformer needs 37 GiB of free commit while it
loads. When the commit runs short, torch does not check ``MapViewOfFile`` and
the storage gets a NULL data pointer: an access violation on the first read
(safetensors 0.8.0, torch 2.16.0). safetensors' "pread" backend still maps the
file once while it opens it, and reads in one thread (about 6 s for the
transformer from the file cache).

``load_safetensors`` reads every tensor into its own allocation, a few threads
at a time (about 2.7 s), and never maps the file. The memory comes from numpy
(the C runtime's malloc): torch's CPU allocator on Windows rounds large blocks
up to 32 MiB, which costs 8 GiB more commit for this transformer.
"""

import contextlib
import json
import math
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict

import numpy as np
import torch

_DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8,
    "U16": torch.uint16, "I16": torch.int16, "U32": torch.uint32, "I32": torch.int32,
    "U64": torch.uint64, "I64": torch.int64,
    "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}
_READ_BLOCK = 1 << 30  # one read() is capped below 2 GiB on Windows


def load_safetensors(path, threads: int = 8) -> Dict[str, torch.Tensor]:
    """The tensors of a ``.safetensors`` file, on the CPU, each in its own
    memory (as ``safetensors.torch.load_file`` returns them, without a memory
    map)."""
    path = os.fspath(path)
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    if sys.byteorder != "little" or any(v["dtype"] not in _DTYPES for v in header.values()):
        from safetensors import safe_open  # other dtypes: safetensors' own reader
        with safe_open(path, framework="pt", backend="pread") as f:
            return {k: f.get_tensor(k) for k in f.keys()}

    base = 8 + header_len
    tensors, jobs = {}, []
    for name, info in header.items():
        dtype, shape = _DTYPES[info["dtype"]], info["shape"]
        start, end = info["data_offsets"]
        nbytes = math.prod(shape) * dtype.itemsize
        if end - start != nbytes:
            raise ValueError(f"{path}: the size of tensor {name!r} does not match its shape")
        if nbytes == 0:
            tensors[name] = torch.empty(shape, dtype=dtype)
            continue
        buf = np.empty(nbytes, dtype=np.uint8)
        tensors[name] = torch.from_numpy(buf).view(dtype).reshape(shape)
        jobs.append((base + start, buf))
    if jobs and max(o + b.nbytes for o, b in jobs) > os.path.getsize(path):
        raise ValueError(f"{path}: the file is shorter than its header says")

    # Contiguous runs of about equal size, one per thread, each read in order.
    jobs.sort(key=lambda j: j[0])
    total = sum(b.nbytes for _, b in jobs)
    n = max(1, min(threads, len(jobs)))
    groups, done = [[] for _ in range(n)], 0
    for offset, buf in jobs:
        groups[min(n - 1, done * n // max(1, total))].append((offset, buf))
        done += buf.nbytes

    def read(group):
        with open(path, "rb", buffering=0) as f:
            for offset, buf in group:
                view = memoryview(buf)
                f.seek(offset)
                pos = 0
                while pos < len(view):
                    got = f.readinto(view[pos:pos + _READ_BLOCK])
                    if not got:
                        raise ValueError(f"{path}: the file ends inside a tensor")
                    pos += got

    groups = [g for g in groups if g]
    if len(groups) == 1:
        read(groups[0])
    elif groups:
        with ThreadPoolExecutor(len(groups)) as pool:
            list(pool.map(read, groups))
    return tensors


@contextlib.contextmanager
def safetensors_without_mmap():
    """Inside the block, ``safetensors.torch.load_file`` of a CPU file (what
    diffusers' ``from_pretrained`` calls, looked up at each call) reads with
    ``load_safetensors``."""
    import safetensors.torch as st

    original = st.load_file

    def load_file(filename, device="cpu", **kwargs):
        if kwargs or str(device) != "cpu":
            return original(filename, device=device, **kwargs)
        return load_safetensors(filename)

    st.load_file = load_file
    try:
        yield
    finally:
        st.load_file = original
