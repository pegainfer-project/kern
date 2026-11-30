"""The kern runtime for a Python host.

`kern.Runtime` is the binding; `kern.load_manifest` verifies a manifest on CPU
and expands every wire constant into plain JSON literals. `kern.host` reads a
resolved manifest's buffers into torch views and binds an engine's tensors to
host states; `kern.group` connects a manifest's ranks over a `torch.distributed`
process group; `kern.trace` keeps every kernel the process runs, named by its
manifest call. All are engine-neutral: what an engine calls its cache or its
batch lives in that engine's adapter.
"""
import json
import os

from kern._kern import HostGraph, Runtime, __version__
from kern._kern import load_manifest as _load_manifest


def load_manifest(path: str | os.PathLike[str]) -> dict:
    """Verify a manifest on CPU and return it with every wire constant expanded."""
    return json.loads(_load_manifest(path))


__all__ = ["HostGraph", "Runtime", "__version__", "load_manifest"]
