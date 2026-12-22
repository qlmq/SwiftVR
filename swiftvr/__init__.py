"""SwiftVR: Real-Time One-Step Generative Video Restoration."""

__version__ = "0.1.0"
__all__ = ["SwiftVRPipeline", "StreamSession"]


def __getattr__(name):
    # Imported on first use (2026-12-22): the command line reads the light modules
    # (progress, encoding, media) before PyTorch, which takes seconds to import.
    if name in __all__:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
