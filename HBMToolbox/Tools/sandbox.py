"""HBMToolbox.Tools.sandbox -- run a process with bubblewrap: no network, little filesystem.

The :class:`~HBMToolbox.Tools.runner.Workspace` limits a script's time and
memory; :class:`Sandbox` limits what it can *reach*. A script (or a render)
started through it sees

* read-only: the operating system (``/usr``, ``/etc``), the Python it runs
  on and every entry of its ``sys.path`` (the venv, the HBMToolbox checkout),
  and the paths the caller names -- for a workspace run, the workspace;
* writable: only the paths the caller names -- for a workspace run, the run's
  own directory -- and an empty ``/tmp`` and ``$HOME`` that vanish with it;
* no network (``--unshare-all``: its own network, pid, ipc and uts namespace),
  and no environment but a known list of variables -- no API keys or tokens
  of the process that started it.

Everything else -- the rest of the home directory, other projects, the source
model's directory, ``~/.ssh`` -- does not exist inside. That matters when the
code is written by a language model: a deck's titles and comments are text the
model reads, and a script is the one way it acts on the machine.

``gpu=True`` also passes the devices (``/dev`` whole) and ``/sys``, for an
offscreen render.

bubblewrap needs unprivileged user namespaces; :func:`available` tries it once
and says why not. Linux only.

Typical use::

    from HBMToolbox.Tools import Sandbox, Workspace

    sandbox = Sandbox()                     # raises SandboxError where bwrap cannot run
    ws = Workspace("model/main.k")
    ws.run("print(len(deck.parts))", sandbox=sandbox)
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

#: Environment variables passed into the sandbox (names, or prefixes ending in ``*``).
ENVIRONMENT = (
    "PATH", "LANG", "LANGUAGE", "LC_*", "TZ", "TERM",
    "PYTHON*", "VIRTUAL_ENV", "HBMTOOLBOX_*",
    "OMP_*", "OPENBLAS_*", "MKL_*",
    "PYOPENGL_*", "MESA_*", "LIBGL_*", "GALLIUM_*", "EGL_*", "__GL*", "__EGL*",
    "__NV_*", "NVIDIA_*", "CUDA_VISIBLE_DEVICES",
)

#: Top-level directories of the operating system, bound read-only (or as the symlinks they are).
SYSTEM = ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/opt")


class SandboxError(RuntimeError):
    """bubblewrap is missing or cannot make its namespaces here."""


class Sandbox:
    """A bubblewrap command line around one process (see the module docstring).

    Parameters
    ----------
    read : sequence of path
        Extra paths every sandboxed process may read (a target model, a
        reference mesh).
    bwrap : str
        The bubblewrap executable.
    check : bool
        Try bubblewrap once now and raise :class:`SandboxError` if it cannot
        run (default).
    """

    def __init__(self, read=(), *, bwrap: str = "bwrap", check: bool = True) -> None:
        self.read = [Path(p).resolve() for p in read]
        self.bwrap = bwrap
        if check:
            reason = available(bwrap)
            if reason:
                raise SandboxError(reason)

    def command(self, *, writable=(), read=(), gpu: bool = False, env=None,
                cwd=None) -> list[str]:
        """The prefix that runs a command inside the sandbox.

        ``writable`` and ``read`` add to the paths the sandbox always has
        (later binds win, so a writable directory may sit inside a read-only
        one). ``env`` is the environment to filter (default: this process's);
        ``cwd`` the working directory inside (default: the first writable path).
        """
        args = [self.bwrap, "--unshare-all", "--die-with-parent",
                "--proc", "/proc", "--tmpfs", "/tmp"]
        args += ["--dev-bind", "/dev", "/dev", "--ro-bind", "/sys", "/sys"] if gpu \
            else ["--dev", "/dev"]
        for top in SYSTEM:
            path = Path(top)
            if path.is_symlink():
                args += ["--symlink", os.readlink(path), top]
            elif path.is_dir():
                args += ["--ro-bind", top, top]
        home = str(Path.home())
        for path in {home, str(Path(home).resolve())}:
            args += ["--tmpfs", path]
        for src, dest in _binds([*_python_paths(), *self.read, *map(Path, read)]):
            args += ["--ro-bind", str(src), str(dest)]
        rw = [Path(p).resolve() for p in writable]
        for src, dest in _binds(map(Path, writable), system=False):
            args += ["--bind", str(src), str(dest)]
        args += ["--clearenv"]
        for name, value in sorted(_environment(os.environ if env is None else env).items()):
            args += ["--setenv", name, value]
        args += ["--setenv", "HOME", home]
        where = cwd if cwd is not None else (rw[0] if rw else None)
        if where is not None:
            args += ["--chdir", str(Path(where).resolve())]
        return args + ["--"]

    def __repr__(self) -> str:
        return f"Sandbox(read={[str(p) for p in self.read]})"


@functools.cache
def available(bwrap: str = "bwrap") -> str | None:
    """``None`` if bubblewrap runs here; otherwise why not, in one line."""
    if not sys.platform.startswith("linux"):
        return f"bubblewrap needs Linux, not {sys.platform}"
    exe = shutil.which(bwrap)
    if exe is None:
        return f"{bwrap} not found (install bubblewrap)"
    try:
        proc = subprocess.run([exe, "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/",
                               "--dev", "/dev", "--proc", "/proc", "true"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{bwrap} does not run: {exc}"
    if proc.returncode != 0:
        why = (proc.stderr.strip().splitlines() or [f"exit status {proc.returncode}"])[-1]
        return (f"{bwrap} cannot make its namespaces ({why}); "
                "check sysctl user.max_user_namespaces and SELinux")
    return None


def _python_paths() -> list[Path]:
    """What the interpreter needs: its prefixes and every existing ``sys.path`` entry."""
    out = [Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).parent,
           Path(sys.executable).resolve().parent,           # where the venv's link points
           Path(__file__).resolve().parents[2]]              # the checkout HBMToolbox is in
    # Each hop of the interpreter's link chain (venv/bin/python -> the installation's
    # python, as written when the venv was made -> ...), under the name the link uses.
    hop = Path(sys.executable)
    for _ in range(40):
        out.append(hop.parent)
        if not hop.is_symlink():
            break
        target = Path(os.readlink(hop))
        hop = target if target.is_absolute() else hop.parent / target
    out += [Path(p) for p in sys.path if p]
    out += [Path(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    return [p for p in out if p.exists()]


def _binds(paths, *, system: bool = True) -> list[tuple[Path, Path]]:
    """(source, destination) pairs binding each path under its real name and, when a
    symlink leads to it (an NFS home, a linked venv), under the name it was given --
    the one a command line uses. Without duplicates or paths inside another one;
    with ``system``, without those inside the operating system's directories, which
    are bound already."""
    pairs = {}
    for path in paths:
        real = path.resolve()
        if not real.exists():
            continue
        for dest in (real, Path(os.path.abspath(path))):
            pairs.setdefault(dest, real)
    kept: list[tuple[Path, Path]] = []
    for dest in sorted(pairs, key=lambda p: len(p.parts)):
        if any(dest == k or k in dest.parents for _, k in kept):
            continue
        if system and any(dest == Path(s) or Path(s) in dest.parents for s in SYSTEM):
            continue
        kept.append((pairs[dest], dest))
    return kept


def _environment(env) -> dict[str, str]:
    """The variables of ``env`` that :data:`ENVIRONMENT` lets in."""
    pattern = re.compile("|".join(
        re.escape(n[:-1]) + ".*" if n.endswith("*") else re.escape(n) for n in ENVIRONMENT))
    return {k: v for k, v in env.items() if pattern.fullmatch(k)}
