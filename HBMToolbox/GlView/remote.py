"""HBMToolbox.GlView.remote -- a viewer window driven from another process.

The MCP server (``scripts-mcp/server.py``) has no window, and a viewer has no
language model; this module is the wire
between them. The viewer runs a :class:`Listener`; the server finds it with
:func:`connect` and sends it commands -- "show these parts, ghost the rest",
"what has the user picked" -- which the viewer carries out on its own GUI
thread and answers.

**What goes over it is a view command and nothing else.** The listener hands
each command to the one handler the viewer gives it, and the viewer's handler
knows the view commands only: it can change what is shown, never the deck and
never a file (the one path it takes, ``load``, is a deck it reads, not one it
writes). It listens on ``127.0.0.1`` only, on a port the system picks, and
every connection must prove it knows a random key before a byte of a command
is read (``multiprocessing.connection``'s challenge). The address and the key
are in a file only the user can read (:func:`address_file`), which is how the
server finds a viewer the user started -- or one it started itself.

Messages are JSON, one per ``send_bytes``: ``{"cmd": name, "args": {...}}``
and the answer ``{"ok": true, "result": ...}`` or ``{"ok": false, "error":
text}``. Not pickle, although the connection could carry it: a key that leaked
would otherwise be code execution in the viewer, where with JSON it is a
picture changed.

No toolkit in here. The viewer passes ``invoke``, which runs a function on its
GUI thread (``wx.CallAfter``); a handler may answer at once or return a
:class:`concurrent.futures.Future` the listener waits on -- how "load this
deck" answers when the deck has been read rather than when reading started.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import tempfile
import threading
from concurrent.futures import Future
from multiprocessing.connection import (
    AuthenticationError,
    Client,
    answer_challenge,
    deliver_challenge,
)
from multiprocessing.connection import Listener as _Listener
from pathlib import Path

log = logging.getLogger(__name__)

#: How long an answer is waited for when the command does not say.
TIMEOUT = 300.0

#: How much longer the client waits than the viewer does: the viewer's own
#: "no answer within" arrives first, unless the viewer itself is stuck.
GRACE = 5.0

#: How long either end waits for the other to prove it knows the key. A
#: connection that stays silent is closed after it; it never holds up another.
HANDSHAKE = 10.0


class RemoteError(RuntimeError):
    """A command the viewer refused or could not carry out, or no viewer at all."""


def address_file() -> Path:
    """Where a running viewer says how to reach it.

    ``$XDG_RUNTIME_DIR/hbmtoolbox/viewer.json`` -- a directory only the user
    can read, cleared at logout -- or ``~/.cache/hbmtoolbox/viewer.json``
    without one; ``HBMTOOLBOX_VIEWER`` overrides both.
    """
    explicit = os.environ.get("HBMTOOLBOX_VIEWER")
    if explicit:
        return Path(explicit)
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(runtime) if runtime else Path.home() / ".cache"
    return base / "hbmtoolbox" / "viewer.json"


#: What a model file is called -- never an address file, which is JSON.
_DECK_SUFFIXES = (".k", ".key", ".dyn", ".inc", ".kw")


def listen_argument(listen, model):
    """``(model, listen)`` from a viewer's command line, a deck given to ``--listen`` undone.

    ``--listen`` takes an optional address file, so ``viewer --listen
    model.k`` gave it the *model*: the viewer listened at ``model.k`` -- which
    no server looks at -- and opened nothing. A value with a deck's suffix is
    the model when none was named, and the viewer listens at the default
    address. With a model named as well, it is an error (``ValueError``).
    """
    if isinstance(listen, str) and listen.lower().endswith(_DECK_SUFFIXES):
        if model:
            raise ValueError(f"--listen {listen}: that is a deck, not an address file "
                             "(write the model first, or --listen at the end)")
        return listen, True
    return model, listen


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:           # somebody else's process: not our viewer
        return False
    return True


class Listener:
    """The viewer's end: accept commands and hand them to ``handle``.

    Parameters
    ----------
    handle : callable
        ``handle(command, args) -> result``: the result is sent back as JSON,
        or a :class:`~concurrent.futures.Future` of it is waited for. An
        exception becomes an error answer with its message; the listener
        keeps running.
    invoke : callable, optional
        ``invoke(fn)`` runs ``fn()`` on the thread that may touch the window
        (``wx.CallAfter``). Default: in the connection's own thread, which is
        what a test without a window wants.
    path : path, optional
        The address file (default :func:`address_file`).
    """

    def __init__(self, handle, *, invoke=None, path=None, handshake: float = HANDSHAKE) -> None:
        self.handle = handle
        self.handshake = handshake
        self.invoke = invoke or (lambda fn: fn())
        self.path = Path(path) if path else address_file()
        self.key = secrets.token_bytes(32)
        self._listener: _Listener | None = None
        self._closed = threading.Event()
        self.address: tuple[str, int] | None = None

    def start(self, **about) -> Listener:
        """Listen, write the address file, and accept in a daemon thread.

        ``about`` goes into the address file beside the address (the viewer
        puts its title there), for whoever lists what is running.
        """
        # No authkey here: multiprocessing would run the challenge inside
        # accept(), where one client that connects and says nothing stops every
        # later one. Each connection's own thread runs it, with a deadline.
        self._listener = _Listener(("127.0.0.1", 0))
        self.address = self._listener.address
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        record = {"host": self.address[0], "port": self.address[1],
                  "key": self.key.hex(), "pid": os.getpid(), **about}
        # Written aside and renamed, so a reader never sees half a file; made
        # 0600 before the key is in it.
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".viewer-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump(record, fh)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        threading.Thread(target=self._accept, daemon=True, name="viewer listener").start()
        log.info("listening on %s:%d (%s)", *self.address, self.path)
        return self

    def close(self) -> None:
        """Stop listening, and take the address file away if it is still ours."""
        self._closed.set()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        try:
            if json.loads(self.path.read_text()).get("pid") == os.getpid():
                self.path.unlink()
        except (OSError, ValueError):
            pass

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                conn = self._listener.accept()
            except OSError:
                return                           # closed
            threading.Thread(target=self._serve, args=(conn,), daemon=True,
                             name="viewer connection").start()

    def _serve(self, conn) -> None:
        with conn:
            try:
                _within(conn, self.handshake, lambda: (deliver_challenge(conn, self.key),
                                                       answer_challenge(conn, self.key)))
            except (AuthenticationError, EOFError, OSError) as exc:
                log.warning("refused a connection that did not prove the key in %g s (%s)",
                            self.handshake, exc or type(exc).__name__)
                return
            while not self._closed.is_set():
                try:
                    raw = conn.recv_bytes()
                except (EOFError, OSError):
                    return
                try:
                    message = json.loads(raw)
                    answer = {"ok": True, "result": self._run(
                        str(message["cmd"]), dict(message.get("args") or {}),
                        float(message.get("timeout") or TIMEOUT))}
                except Exception as exc:          # noqa: BLE001 -- answered, not raised
                    answer = {"ok": False, "error": str(exc) or type(exc).__name__}
                try:
                    conn.send_bytes(json.dumps(answer).encode())
                except (OSError, TypeError, ValueError) as exc:
                    log.warning("could not answer: %s", exc)
                    return

    def _run(self, command: str, args: dict, timeout: float):
        """Run the handler where ``invoke`` puts it, and wait for its answer."""
        box: Future = Future()

        def task():
            try:
                result = self.handle(command, args)
            except BaseException as exc:          # noqa: BLE001 -- carried back
                box.set_exception(exc)
                return
            if isinstance(result, Future):
                result.add_done_callback(lambda f: _chain(f, box))
            else:
                box.set_result(result)

        self.invoke(task)
        try:
            return box.result(timeout=timeout)
        except TimeoutError:
            raise RemoteError(f"{command}: no answer within {timeout:g} s") from None


def _within(conn, seconds: float, step) -> None:
    """Run ``step`` (a blocking exchange on ``conn``) or cut the connection after ``seconds``.

    Shutting the socket down wakes a read blocked in another call, where
    closing it would not; the connection then fails with an OSError or EOFError.
    """
    sock = socket.socket(fileno=conn.fileno())
    timer = threading.Timer(seconds, lambda: _shutdown(sock))
    timer.start()
    try:
        step()
    finally:
        timer.cancel()
        sock.detach()                            # the fd stays the connection's


def _shutdown(sock) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _chain(source: Future, target: Future) -> None:
    exc = source.exception()
    if exc is not None:
        target.set_exception(exc)
    else:
        target.set_result(source.result())


class Viewer:
    """The server's end: one connection to a running viewer."""

    def __init__(self, host: str, port: int, key: bytes, pid: int | None = None,
                 about: dict | None = None, handshake: float = HANDSHAKE) -> None:
        self.pid = pid
        self.about = about or {}
        conn = Client((host, port))
        try:
            # The listener's side in reverse, and with a deadline: a viewer that
            # is stopped still accepts (the system does), but never answers.
            _within(conn, handshake, lambda: (answer_challenge(conn, key),
                                              deliver_challenge(conn, key)))
        except BaseException:
            conn.close()
            raise
        self._conn = conn
        self._lock = threading.Lock()

    def call(self, command: str, timeout: float = TIMEOUT, **args):
        """Send one command and return its result; :class:`RemoteError` if refused.

        A command that is not answered in time closes the connection: its
        answer may still come, and read by the next call it would be taken for
        that call's. Every later call then fails, and the caller reconnects.
        """
        with self._lock:
            if self._conn is None:
                raise RemoteError("the connection to the viewer was closed")
            try:
                self._conn.send_bytes(json.dumps({"cmd": command, "args": args,
                                                  "timeout": timeout}).encode())
                if not self._conn.poll(timeout + GRACE):
                    self._drop()
                    raise RemoteError(f"{command}: the viewer did not answer within "
                                      f"{timeout + GRACE:g} s")
                answer = json.loads(self._conn.recv_bytes())
            except (EOFError, OSError, ValueError) as exc:
                self._drop()
                raise RemoteError(f"the viewer went away ({exc or type(exc).__name__})") from None
        if not answer.get("ok"):
            raise RemoteError(answer.get("error") or f"{command} failed")
        return answer.get("result")

    def close(self) -> None:
        with self._lock:
            self._drop()

    def _drop(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None


def connect(path=None) -> Viewer | None:
    """The viewer the address file names, connected -- or ``None`` if none is running.

    A file left behind is removed, so the next start does not trip over it:
    one whose viewer died, and one whose port nobody listens on any more (the
    pid lives on in another process, or the viewer stopped listening without
    taking it away). A viewer that is there but does not answer keeps its file.
    """
    path = Path(path) if path else address_file()
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    pid = record.get("pid")
    if pid is not None and not _pid_alive(int(pid)):
        path.unlink(missing_ok=True)
        return None
    about = {k: v for k, v in record.items() if k not in ("host", "port", "key", "pid")}
    try:
        return Viewer(record["host"], int(record["port"]), bytes.fromhex(record["key"]),
                      pid=pid, about=about)
    except ConnectionRefusedError:
        log.info("nobody listens where %s says; removed", path)
        path.unlink(missing_ok=True)
        return None
    except (OSError, EOFError, KeyError, ValueError, AuthenticationError) as exc:
        log.info("no viewer at %s: %s", path, exc)
        return None
