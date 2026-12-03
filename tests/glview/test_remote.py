"""The wire between the MCP server and a viewer: commands in, answers out, nothing else."""

from __future__ import annotations

import json
import os
import stat
import threading
from concurrent.futures import Future
from multiprocessing.connection import AuthenticationError, Client

import pytest
from HBMToolbox.GlView import remote


@pytest.fixture
def listening(tmp_path):
    """A listener over a recording handler, and a connected client."""
    seen = []

    def handle(command, args):
        seen.append((command, args))
        if command == "fail":
            raise ValueError("no such part: 7")
        if command == "later":
            future = Future()
            threading.Timer(0.05, future.set_result, args=({"loaded": args["path"]},)).start()
            return future
        return {"echo": command, **args}

    listener = remote.Listener(handle, path=tmp_path / "viewer.json").start(title="test")
    viewer = remote.connect(tmp_path / "viewer.json")
    yield listener, viewer, seen
    viewer.close()
    listener.close()


def test_a_command_is_answered(listening):
    _, viewer, seen = listening
    assert viewer.call("isolate", parts=[1, 2]) == {"echo": "isolate", "parts": [1, 2]}
    assert seen == [("isolate", {"parts": [1, 2]})]


def test_a_refusal_comes_back_as_an_error_and_the_listener_goes_on(listening):
    _, viewer, _ = listening
    with pytest.raises(remote.RemoteError, match="no such part: 7"):
        viewer.call("fail")
    assert viewer.call("ping") == {"echo": "ping"}


def test_a_future_is_waited_for(listening):
    _, viewer, _ = listening
    assert viewer.call("later", path="a.k") == {"loaded": "a.k"}


def test_the_handler_runs_where_invoke_puts_it(tmp_path):
    threads = []
    ran_in = []

    def invoke(fn):
        worker = threading.Thread(target=fn, name="gui")
        threads.append(worker)
        worker.start()

    listener = remote.Listener(lambda c, a: ran_in.append(threading.current_thread().name),
                               invoke=invoke, path=tmp_path / "v.json").start()
    viewer = remote.connect(tmp_path / "v.json")
    try:
        viewer.call("ping")
    finally:
        viewer.close()
        listener.close()
    assert ran_in == ["gui"]


def test_the_address_file_is_the_users_alone_and_names_the_viewer(listening, tmp_path):
    listener, viewer, _ = listening
    path = tmp_path / "viewer.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    record = json.loads(path.read_text())
    assert record["host"] == "127.0.0.1" and record["pid"] == os.getpid()
    assert viewer.about == {"title": "test"}


def test_a_client_without_the_key_is_refused(listening):
    listener, _, seen = listening
    with pytest.raises((AuthenticationError, EOFError, OSError)):
        conn = Client(listener.address, authkey=b"wrong" * 8)
        conn.send_bytes(b'{"cmd": "ping"}')
        conn.recv_bytes()
    assert seen == []


def test_closing_removes_the_address_file(tmp_path):
    listener = remote.Listener(lambda c, a: None, path=tmp_path / "v.json").start()
    listener.close()
    assert not (tmp_path / "v.json").exists()
    assert remote.connect(tmp_path / "v.json") is None


def test_a_file_left_by_a_dead_viewer_is_cleared(tmp_path):
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"host": "127.0.0.1", "port": 1, "key": "00", "pid": 2 ** 22 + 7}))
    assert remote.connect(path) is None
    assert not path.exists()


def test_no_file_is_no_viewer(tmp_path):
    assert remote.connect(tmp_path / "none.json") is None


def test_an_unanswered_command_closes_the_connection(tmp_path, monkeypatch):
    # The late answer must not be read as the next command's.
    import time

    monkeypatch.setattr(remote, "GRACE", 0.05)
    release = threading.Event()

    def handle(command, args):
        if command == "slow":
            release.wait(5)
            return "late"
        return command

    # The default invoke runs the handler in the connection's thread: a stuck
    # handler is a stuck listener, which never sends its own "no answer".
    listener = remote.Listener(handle, path=tmp_path / "v.json").start()
    viewer = remote.connect(tmp_path / "v.json")
    try:
        with pytest.raises(remote.RemoteError, match="did not answer"):
            viewer.call("slow", timeout=0.05)
        release.set()
        time.sleep(0.1)
        with pytest.raises(remote.RemoteError, match="closed"):
            viewer.call("ping")
        again = remote.connect(tmp_path / "v.json")
        assert again.call("ping") == "ping"
        again.close()
    finally:
        release.set()
        viewer.close()
        listener.close()


def test_a_silent_connection_neither_blocks_others_nor_stays(tmp_path):
    import socket
    import time

    listener = remote.Listener(lambda c, a: c, path=tmp_path / "v.json",
                               handshake=0.3).start()
    silent = socket.create_connection(listener.address)
    try:
        viewer = remote.connect(tmp_path / "v.json")       # answered while one waits
        assert viewer.call("ping") == "ping"
        viewer.close()
        silent.settimeout(5)
        start = time.monotonic()
        while silent.recv(4096):                            # the challenge, then closed
            pass
        assert time.monotonic() - start < 4
    finally:
        silent.close()
        listener.close()


def test_a_viewer_that_never_answers_is_given_up_on(tmp_path):
    import socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()                     # accepts (the system does), says nothing
    try:
        with pytest.raises((EOFError, OSError)):
            remote.Viewer(*server.getsockname(), key=b"k" * 32, handshake=0.3)
    finally:
        server.close()


def test_a_file_nobody_listens_behind_is_cleared(tmp_path):
    import socket

    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()                        # a port nobody listens on
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"host": "127.0.0.1", "port": port, "key": "00",
                                "pid": os.getpid()}))       # a live pid, not a viewer
    assert remote.connect(path) is None
    assert not path.exists()


def test_a_deck_given_to_listen_is_the_model():
    assert remote.listen_argument("THUMS/main.k", None) == ("THUMS/main.k", True)
    assert remote.listen_argument("/run/viewer.json", "main.k") == ("main.k", "/run/viewer.json")
    assert remote.listen_argument(True, "main.k") == ("main.k", True)
    assert remote.listen_argument(None, "main.k") == ("main.k", None)
    with pytest.raises(ValueError, match="that is a deck"):
        remote.listen_argument("other.key", "main.k")
