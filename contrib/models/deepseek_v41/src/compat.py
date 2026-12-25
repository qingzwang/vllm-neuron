# SPDX-License-Identifier: Apache-2.0
"""Runtime services of the engines on libtorch-neuronx-lite.

lite tracks completion per output tensor only: ``torch.neuron.synchronize()`` does not wait for programs, a write to an
input of a running program does not wait either, and a read of any pending output may wait for programs queued behind it.
The engines queue programs and reuse input buffers, so this module counts launches and compares them with the runtime's
completed-sequence number (``nrta_get_sequence``). Every program must be compiled with ``compile_program``.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import ctypes
import functools
import hashlib
import os
import pathlib
import re
import time

import torch

_XU_COMPUTE = 1
_SEQ_MASK = (1 << 48) - 1
# Programs in flight; below NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS, where the runtime refuses a launch
MAX_IN_FLIGHT = 24
WAIT_TIMEOUT_S = float(os.environ.get("DSV41_WAIT_TIMEOUT_S", "300"))

_COMPILE_ONLY = contextvars.ContextVar("dsv41_compile_only", default=False)

# Options of the decode kernels
DECODE_COMPILER_ARGS = [
    "--model-type",
    "transformer",
    "--auto-cast=none",
    "-O2",
    "--internal-backend-options=--skip-pass=address_rotation_sb",
]


@functools.lru_cache(maxsize=1)
def _libnrt():
    lib = ctypes.CDLL("libnrt.so.1")
    lib.nrta_get_sequence.argtypes = [
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nrta_get_sequence.restype = ctypes.c_int
    lib.nrt_get_vnc_memory_stats.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.nrt_get_vnc_memory_stats.restype = ctypes.c_int
    return lib


def _completed() -> int:
    seq = ctypes.c_uint64(0)
    status = _libnrt().nrta_get_sequence(0, _XU_COMPUTE, 0, ctypes.byref(seq))
    if status != 0:
        raise RuntimeError(f"nrta_get_sequence failed with status {status}")
    return seq.value & _SEQ_MASK


class _Launches:
    """Launch count of this process, in the runtime's sequence numbers."""

    last = None  # sequence number of the newest launch

    @classmethod
    def before(cls) -> None:
        if cls.last is None:
            cls.last = _completed()
        elif cls.last - _completed() >= MAX_IN_FLIGHT:
            _wait_for(cls.last - MAX_IN_FLIGHT + 1)

    @classmethod
    def after(cls) -> None:
        cls.last += 1


def _wait_for(seq: int) -> None:
    deadline = None
    n = 0
    while _completed() < seq:
        n += 1
        time.sleep(0 if n < 20000 else 1e-4)
        if n % 1024 == 0:
            now = time.monotonic()
            deadline = deadline or now + WAIT_TIMEOUT_S
            if now > deadline:
                raise RuntimeError(
                    f"program {seq} not complete after {WAIT_TIMEOUT_S:.0f} s (completed {_completed()})"
                )


class Event:
    """Completion of the newest program launched when the event was made."""

    def __init__(self):
        self.seq = _Launches.last

    def query(self) -> bool:
        return self.seq is None or _completed() >= self.seq

    def synchronize(self) -> None:
        if self.seq is not None:
            _wait_for(self.seq)


def record_event() -> Event:
    return Event()


def synchronize() -> None:
    """Wait for every launched program."""
    Event().synchronize()


# --- programs
def compile_backend_name() -> str:
    from vllm_neuron import envs

    return envs.get_compile_backend_name()


def _pin_compiler_env() -> None:
    """lite adds and removes these variables around a compile that runs on another thread. Removing one moves the
    environment while that thread starts the compiler (``posix_spawn failed: Bad address``); replacing one does not."""
    from libtorch_neuronx_lite.compile import native_backend

    os.environ.setdefault("NEURON_CC_FLAGS", " ")
    os.environ.setdefault(native_backend._NATIVE_PRECOMPILE_ENV, "0")


def compile_program(fn, **options):
    """``torch.compile`` for the device. The compiler arguments are those of the ``compile_scope`` around its first call."""
    _pin_compiler_env()
    compiled = torch.compile(
        fn,
        backend=compile_backend_name(),
        fullgraph=True,
        dynamic=False,
        **({"options": options} if options else {}),
    )

    def launch(*args):
        if _COMPILE_ONLY.get():
            return compiled(*args)
        _Launches.before()
        out = compiled(*args)
        _Launches.after()
        return out

    return launch


@contextlib.contextmanager
def compile_scope(compiler_args):
    from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

    with scoped_compiler_args(list(compiler_args)):
        yield


@contextlib.contextmanager
def compile_only():
    """Compile into the shared cache without loading or running."""
    from libtorch_neuronx_lite.compile.native_backend import native_precompile

    token = _COMPILE_ONLY.set(True)
    try:
        with native_precompile():
            yield
    finally:
        _COMPILE_ONLY.reset(token)


# Modules that call kernels but hold nothing a kernel is traced from
_HOST_ONLY = {"engine.py", "decode.py", "host.py", "weights.py", "dist.py", "programs.py", "inputs.py"}


def _hashed(root: pathlib.Path, path: pathlib.Path) -> bool:
    return path.name not in _HOST_ONLY and (path.parent != root or path.name == "handoff_kernel.py")


def _imports(root: pathlib.Path, path: pathlib.Path) -> set[pathlib.Path]:
    """The files of this package that a file imports, at any level of its code."""
    found = set()
    package = path.parent.relative_to(root).parts
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            parts = node.module.split(".") if node.module else []
            if node.level:
                parts = [*package[: len(package) - node.level + 1], *parts]
            elif parts[0] == __package__:
                parts = parts[1:]
            else:
                continue
            targets = [parts] + [[*parts, alias.name] for alias in node.names]
        elif isinstance(node, ast.Import):
            targets = [n[1:] for n in (alias.name.split(".") for alias in node.names) if n[0] == __package__]
        else:
            continue
        for target in filter(None, targets):
            base = root.joinpath(*target)
            found.update(f for f in (base.with_name(base.name + ".py"), base / "__init__.py") if f.exists())
    return found


@functools.lru_cache(maxsize=None)
def _build_digest(part: str) -> str:
    """What the kernels of a part of the package ("gk": decode, "pf": prefill) are made from: its whole source and every
    file that imports, the kernel library's path, and the DSV41 switches named in those files. A change of a decode
    kernel then leaves the prefill's programs in the cache."""
    root = pathlib.Path(__file__).parent
    own = {"gk": ("gk",), "pf": ("pf", "cp")}[part]
    queue = [f for folder in own for f in (root / folder).rglob("*.py")] + [root / "handoff_kernel.py"]
    files = set()
    while queue:
        path = queue.pop()
        if path not in files and _hashed(root, path):
            files.add(path)
            queue.extend(_imports(root, path))
    h = hashlib.sha256()
    switches = set()
    for path in sorted(files):
        source = path.read_bytes()
        h.update(path.relative_to(root).as_posix().encode())
        h.update(source)
        switches.update(name.decode() for name in re.findall(rb"DSV41[A-Z0-9_]*", source))
    for name in sorted(switches & os.environ.keys()):
        if "/" not in os.environ[name]:
            h.update(f"{name}={os.environ[name]};".encode())
    import nkilib

    h.update(str(nkilib.__file__).encode())
    return h.hexdigest()


def _part(func) -> str:
    module = (func.__module__ or "").removeprefix(f"{__package__}.")
    return "pf" if module.split(".")[0] in ("pf", "cp") else "gk"


@torch._dynamo.assume_constant_result  # some kernels are first wrapped inside a trace, where hashing cannot be traced
def _tag_kernel(func) -> bool:
    if not hasattr(func, "_dsv41_key"):
        bound = [getattr(func, "_dsv41_bound", ""), func.__defaults__]
        bound += [repr(c.cell_contents) for c in func.__closure__ or ()]
        bound = re.sub(r" at 0x[0-9a-f]+", "", repr(bound))  # equal on every rank
        func._dsv41_key = hashlib.sha256(f"{_build_digest(_part(func))}|{bound}".encode()).hexdigest()[:16]
        func.__qualname__ = f"{func.__qualname__}.{func._dsv41_key}"
    return True


def wrap_nki(kernel, **kwargs):
    """``kernel`` as a torch operation.

    lite's kernel cache key holds the source of the kernel function but not what it calls, closes over or was bound to
    (``gk.program``): different kernels would share an entry. The key also holds ``__qualname__``, so the rest goes there.
    """
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as wrap

    _tag_kernel(kernel.func)
    return wrap(kernel, **kwargs)


# --- device I/O
class UploadRing:
    """Fixed device buffers for one input. ``put`` waits for the program that last read the buffer it overwrites."""

    def __init__(self, shape, dtype, dev, size: int = 2):
        self.buffers = [torch.zeros(tuple(shape), dtype=dtype).to(dev) for _ in range(size)]
        self.events = [None] * size
        self.next = 0
        self.current = None

    def put(self, host):
        i = self.next
        self.next = (i + 1) % len(self.buffers)
        if self.events[i] is not None:
            self.events[i].synchronize()
        self.buffers[i].copy_(host)
        self.current = i
        return self.buffers[i]

    def used(self) -> None:
        """Call right after the launch that reads the last ``put``."""
        self.events[self.current] = record_event()


def readback_many(tensors, event) -> list:
    event.synchronize()
    return [t.cpu() for t in tensors]


def memory_used() -> int:
    """Bytes the runtime holds on this rank's core."""

    class Stats(ctypes.Structure):
        _fields_ = [("bytes_used", ctypes.c_size_t), ("bytes_limit", ctypes.c_size_t)]

    stats, out = Stats(), ctypes.c_size_t(0)
    status = _libnrt().nrt_get_vnc_memory_stats(
        0, ctypes.byref(stats), ctypes.sizeof(stats), ctypes.byref(out)
    )
    if status != 0:
        raise RuntimeError(f"nrt_get_vnc_memory_stats failed with status {status}")
    return int(stats.bytes_used)


# --- ranks
def barrier(group=None) -> None:
    """Host barrier. ``dist.barrier`` asks torch for the accelerator, which lite does not register."""
    torch.distributed.all_reduce(torch.zeros(1), group=group)


class Group:
    """One cell of a partition of the world, with the partition registered for the collectives of a graph."""

    def __init__(self, cells, rank: int):
        import torch.distributed as dist
        from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

        for cell in cells:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                self.device_group = self.cpu_group = pg
                self.ranks = list(cell)
                self.rank_in_group = cell.index(rank)
        register_mesh(self.device_group.group_name, [list(c) for c in cells])
