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

``load_safetensors_into`` fills tensors that are already on the GPU (in their
final dtype) while it reads the file: 8 MiB at a time per thread through pinned
memory, converted on the GPU (larger blocks were no faster, and the GPU buffers
add to the peak of a 4K run, which is while loading). The transformer is ready
in about 3.2 s instead of 7.4 s (read into CPU memory, pack the projections,
convert to bfloat16 and copy), with the same values (the float32 -> bfloat16
rounding is the same on the GPU).
"""

import json
import math
import os
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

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


def _read_header(path):
    """``(offset of the data, {name: info})`` of a ``.safetensors`` file."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return 8 + header_len, header


def _read_exact(f, offset, view, path):
    f.seek(offset)
    pos = 0
    while pos < len(view):
        got = f.readinto(view[pos:pos + _READ_BLOCK])
        if not got:
            raise ValueError(f"{path}: the file ends inside a tensor")
        pos += got


def load_safetensors(path, threads: int = 8) -> Dict[str, torch.Tensor]:
    """The tensors of a ``.safetensors`` file, on the CPU, each in its own
    memory (as ``safetensors.torch.load_file`` returns them, without a memory
    map)."""
    path = os.fspath(path)
    base, header = _read_header(path)
    if sys.byteorder != "little" or any(v["dtype"] not in _DTYPES for v in header.values()):
        from safetensors import safe_open  # other dtypes: safetensors' own reader
        with safe_open(path, framework="pt", backend="pread") as f:
            return {k: f.get_tensor(k) for k in f.keys()}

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
                _read_exact(f, offset, memoryview(buf), path)

    groups = [g for g in groups if g]
    if len(groups) == 1:
        read(groups[0])
    elif groups:
        with ThreadPoolExecutor(len(groups)) as pool:
            list(pool.map(read, groups))
    return tensors


def load_safetensors_into(path, targets: Dict[str, torch.Tensor], threads: int = 8,
                          block: int = 8 << 20) -> List[str]:
    """Copy the tensors of a ``.safetensors`` file into ``targets`` (name ->
    contiguous tensor of the same shape on one CUDA device, any dtype: the
    values are converted as ``Tensor.to`` converts them). The file is read
    ``block`` bytes at a time by ``threads`` threads, each with a pinned buffer
    and a stream, so the reading, the copies to the GPU and the conversions
    overlap. Returns the names in the file that are not in ``targets``."""
    path = os.fspath(path)
    base, header = _read_header(path)
    if sys.byteorder != "little":
        raise ValueError("load_safetensors_into needs a little-endian machine")
    missing = [k for k in targets if k not in header]
    if missing:
        raise KeyError(f"{path}: no tensor {missing[0]!r} (and {len(missing) - 1} more)"
                       if len(missing) > 1 else f"{path}: no tensor {missing[0]!r}")
    devices = {t.device for t in targets.values()}
    if len(devices) > 1 or any(d.type != "cuda" for d in devices):
        raise ValueError("load_safetensors_into fills tensors on one CUDA device")

    # Pieces of at most ``block`` bytes: (file offset, bytes, target, source dtype, first element).
    pieces = []
    for name, t in targets.items():
        info = header[name]
        src = _DTYPES.get(info["dtype"])
        if src is None:
            raise ValueError(f"{path}: tensor {name!r} has an unsupported dtype {info['dtype']}")
        if list(t.shape) != list(info["shape"]):
            raise ValueError(f"{path}: tensor {name!r} has the shape {info['shape']}, "
                             f"expected {list(t.shape)}")
        if not t.is_contiguous():
            raise ValueError(f"tensor {name!r} is not contiguous")
        start, end = info["data_offsets"]
        size = src.itemsize
        if end - start != t.numel() * size:
            raise ValueError(f"{path}: the size of tensor {name!r} does not match its shape")
        per = max(1, block // size)
        for e0 in range(0, t.numel(), per):
            e1 = min(t.numel(), e0 + per)
            pieces.append((base + start + e0 * size, (e1 - e0) * size, t, src, e0))
    pieces.sort(key=lambda p: p[0])
    if pieces and pieces[-1][0] + pieces[-1][1] > os.path.getsize(path):
        raise ValueError(f"{path}: the file is shorter than its header says")

    # Reads: runs of pieces that follow each other in the file and fit in a block.
    reads = []  # [start, bytes, [(offset in the block, bytes, target, dtype, first element)]]
    for offset, nbytes, t, src, e0 in pieces:
        last = reads[-1] if reads else None
        if (last is None or offset != last[0] + last[1] or last[1] + nbytes > block
                or last[1] % src.itemsize):
            last = [offset, 0, []]
            reads.append(last)
        last[2].append((last[1], nbytes, t, src, e0))
        last[1] += nbytes

    device = next(iter(devices)) if devices else None
    lock, next_read, errors = threading.Lock(), [0], []
    cudart = torch.cuda.cudart() if reads else None

    def work():
        # numpy memory registered with CUDA: exactly ``block`` bytes, released after.
        host = torch.from_numpy(np.empty(block, dtype=np.uint8))
        err = cudart.cudaHostRegister(host.data_ptr(), block, 0)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister failed: {err}")
        try:
            staging = torch.empty(block, dtype=torch.uint8, device=device)
            stream = torch.cuda.Stream(device)
            done = None
            view = memoryview(host.numpy())
            # Grad mode is per thread: the targets may be parameters.
            with open(path, "rb", buffering=0) as f, torch.cuda.stream(stream), torch.no_grad():
                while not errors:
                    with lock:
                        i = next_read[0]
                        next_read[0] += 1
                    if i >= len(reads):
                        break
                    start, nbytes, parts = reads[i]
                    if done is not None:
                        done.synchronize()  # the buffer has been copied to the GPU
                    _read_exact(f, start, view[:nbytes], path)
                    staging[:nbytes].copy_(host[:nbytes], non_blocking=True)
                    for off, n, t, src, e0 in parts:
                        t.view(-1)[e0:e0 + n // src.itemsize].copy_(staging[off:off + n].view(src))
                    done = torch.cuda.Event()
                    done.record(stream)
            stream.synchronize()
        finally:
            cudart.cudaHostUnregister(host.data_ptr())

    def run():
        try:
            work()
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors.append(e)

    n = max(1, min(threads, len(reads)))
    workers = [threading.Thread(target=run, daemon=True) for _ in range(n)] if reads else []
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    if errors:
        raise errors[0]
    return [k for k in header if k not in targets]
