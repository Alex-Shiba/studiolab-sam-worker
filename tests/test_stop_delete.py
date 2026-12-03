"""The worker deletes its own instance when Vast stops the container (self_destruct.retire_on_stop). Offline: no call leaves."""

import http.client
import io
import json
import signal
import threading
import time
import urllib.error

import pytest

import self_destruct
import worker

ENV = {"CONTAINER_ID": "123", "CONTAINER_API_KEY": "fake-container-secret", "SAM_SELF_DESTRUCT_IDLE_S": "540"}


class Calls:
    """A fake console call: records its arguments, answers with `result` or raises it."""

    def __init__(self, result):
        self.calls, self.result = [], result

    def __call__(self, instance_id, key):
        self.calls.append((instance_id, key))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def test_a_stop_deletes_once_then_exits():
    logs, ask, delete = [], Calls((200, "stopped")), Calls(204)
    handle = self_destruct.stop_handler(logs.append, env=ENV, delete=delete, ask=ask)
    with pytest.raises(SystemExit) as stopped:
        handle(signal.SIGTERM, None)
    assert stopped.value.code == 0
    assert ask.calls == delete.calls == [("123", "fake-container-secret")]
    assert logs == ["SAM_SELF_DESTRUCT stop status=204 intended=stopped"]
    # A TERM that comes after the first one has done its work changes nothing.
    assert handle(signal.SIGTERM, None) is None
    assert len(delete.calls) == 1


def test_second_term_while_deleting_cannot_cut_the_call_short():
    logs, nested = [], []
    handle = None

    def delete(instance_id, key):
        # A second TERM arrives in the middle of the call: it must return, not raise out of the first handler.
        nested.append(handle(signal.SIGTERM, None))
        return 200

    handle = self_destruct.stop_handler(logs.append, env=ENV, delete=delete, ask=Calls((200, "stopped")))
    with pytest.raises(SystemExit):
        handle(signal.SIGTERM, None)
    assert nested == [None]
    assert logs == ["SAM_SELF_DESTRUCT stop status=200 intended=stopped"]


@pytest.mark.parametrize("answer, line", [
    # Vast restarts the instance (a failed health after a success) or someone stops the program by hand: the machine stays.
    ((200, "running"), "SAM_SELF_DESTRUCT stop skipped=intended_running"),
    # Already deleted (the idle deletion, or Vast's own destroy): nothing left to do.
    ((404, None), "SAM_SELF_DESTRUCT stop skipped=gone"),
])
def test_a_restart_or_a_gone_instance_is_not_deleted(answer, line):
    logs, delete = [], Calls(204)
    self_destruct.retire_on_stop(logs.append, env=ENV, delete=delete, ask=Calls(answer))
    assert delete.calls == []
    assert logs == [line]


@pytest.mark.parametrize("answer", [OSError("network"), (500, None), (200, None), (200, "exited")])
def test_an_answer_that_does_not_say_running_deletes(answer):
    logs, delete = [], Calls(OSError("network"))
    self_destruct.retire_on_stop(logs.append, env={**ENV, "SAM_SELF_DESTRUCT_IDLE_S": "soon"}, delete=delete, ask=Calls(answer))
    assert delete.calls == [("123", "fake-container-secret")]
    wanted = answer[1] if isinstance(answer, tuple) and answer[1] else "unknown"
    assert logs == [f"SAM_SELF_DESTRUCT stop status=network_error intended={wanted}"]
    assert "fake-container-secret" not in " ".join(logs)


@pytest.mark.parametrize("env, reason", [
    ({**ENV, "SAM_SELF_DESTRUCT_IDLE_S": "0"}, "disabled"),
    ({"CONTAINER_ID": "123"}, "no_container_key"),
    ({"CONTAINER_API_KEY": "fake-container-secret"}, "no_container_id"),
])
def test_stop_deletion_skipped(env, reason):
    logs, ask, delete = [], Calls((200, "stopped")), Calls(204)
    self_destruct.retire_on_stop(logs.append, env=env, delete=delete, ask=ask)
    assert ask.calls == delete.calls == []
    assert logs == [f"SAM_SELF_DESTRUCT stop skipped={reason}"]


class Response:
    def __init__(self, status=202, body=b""):
        self.status, self.body = status, body

    def read(self, limit):
        return self.body[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Opener:
    def __init__(self, outcome):
        self.outcome, self.requests = outcome, []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def test_both_calls_fit_the_stop_grace():
    assert self_destruct.STOP_ASK_S + self_destruct.STOP_DELETE_S < 10


def test_delete_now_request_status_and_errors():
    opener = Opener(Response(202))
    assert self_destruct.delete_instance_now("12/3", "fake-container-secret", opener=opener) == 202
    request, timeout = opener.requests[0]
    assert request.get_method() == "DELETE"
    assert request.full_url == "https://console.vast.ai/api/v0/instances/12%2F3/"
    assert request.get_header("Authorization") == "Bearer fake-container-secret"
    assert timeout == self_destruct.STOP_DELETE_S
    gone = urllib.error.HTTPError("https://console.vast.ai/x", 404, "fake-container-secret", {}, io.BytesIO(b""))
    assert self_destruct.delete_instance_now("123", "k", opener=Opener(gone)) == 404
    for failure in (urllib.error.URLError("fake-container-secret at https://console.vast.ai"), TimeoutError("fake-container-secret")):
        with pytest.raises(OSError) as error:
            self_destruct.delete_instance_now("123", "fake-container-secret", opener=Opener(failure))
        assert str(error.value) == "network"
        assert error.value.__cause__ is None and error.value.__suppress_context__


@pytest.mark.parametrize("body, wanted", [
    ({"instances": {"intended_status": "stopped", "actual_status": "running"}}, "stopped"),
    ({"instances": [{"intended_status": "running"}]}, "running"),
    ({"intended_status": "running"}, "running"),
    ({"instances": [{"intended_status": "running"}, {"intended_status": "stopped"}]}, None),
    ({"instances": {"intended_status": "Run ning!"}}, None),
    ({"instances": {"intended_status": 7}}, None),
    ("not json", None),
])
def test_intended_status_now_reads_only_a_plain_word(body, wanted):
    raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    opener = Opener(Response(200, raw))
    assert self_destruct.intended_status_now("123", "fake-container-secret", opener=opener) == (200, wanted)
    request, timeout = opener.requests[0]
    assert request.get_method() == "GET"
    assert request.full_url == "https://console.vast.ai/api/v0/instances/123/"
    assert timeout == self_destruct.STOP_ASK_S


def test_intended_status_now_statuses_and_errors():
    gone = urllib.error.HTTPError("https://console.vast.ai/x", 404, "fake-container-secret", {}, io.BytesIO(b""))
    assert self_destruct.intended_status_now("123", "k", opener=Opener(gone)) == (404, None)
    huge = Response(200, json.dumps({"instances": {"intended_status": "running", "pad": "x" * 1_000_100}}).encode())
    assert self_destruct.intended_status_now("123", "k", opener=Opener(huge)) == (200, None)
    with pytest.raises(OSError) as error:
        self_destruct.intended_status_now("123", "fake-container-secret", opener=Opener(urllib.error.URLError("fake-container-secret")))
    assert str(error.value) == "network"


def test_calls_never_follow_a_redirect(monkeypatch):
    built = []

    def build_opener(*handlers):
        built.extend(handlers)
        return Opener(Response(202))

    monkeypatch.setattr(self_destruct.urllib.request, "build_opener", build_opener)
    assert self_destruct.delete_instance_now("123", "k") == 202
    assert built == [self_destruct._NoRedirect]
    assert self_destruct._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://elsewhere.example/") is None


def test_each_call_is_bounded_in_wall_clock_time(monkeypatch):
    # A question or a DELETE that never ends (DNS, TLS, a body that trickles in) cannot hold the stop past its grace.
    monkeypatch.setattr(self_destruct, "STOP_ASK_S", 0.2)
    monkeypatch.setattr(self_destruct, "STOP_DELETE_S", 0.2)
    never = threading.Event()
    try:
        logs, delete = [], Calls(204)
        started = time.monotonic()
        self_destruct.retire_on_stop(logs.append, env=ENV, delete=delete, ask=lambda instance_id, key: never.wait(30))
        assert time.monotonic() - started < 1.5
        assert delete.calls == [("123", "fake-container-secret")]
        assert logs == ["SAM_SELF_DESTRUCT stop status=204 intended=unknown"]
        logs = []
        started = time.monotonic()
        self_destruct.retire_on_stop(logs.append, env=ENV, delete=lambda instance_id, key: never.wait(30), ask=Calls((200, "stopped")))
        assert time.monotonic() - started < 1.5
        # Past its deadline the DELETE may still complete: said as such.
        assert logs == ["SAM_SELF_DESTRUCT stop status=timeout intended=stopped"]
    finally:
        never.set()


@pytest.mark.parametrize("failure", [http.client.IncompleteRead(b"partial"), RecursionError(), TypeError()])
def test_any_failure_of_the_question_still_deletes(failure):
    logs, delete = [], Calls(204)
    self_destruct.retire_on_stop(logs.append, env=ENV, delete=delete, ask=Calls(failure))
    assert delete.calls == [("123", "fake-container-secret")]
    assert logs == ["SAM_SELF_DESTRUCT stop status=204 intended=unknown"]


def test_a_log_that_fails_never_stops_the_exit():
    def broken(line):
        raise BrokenPipeError("tee is gone")

    delete = Calls(204)
    handle = self_destruct.stop_handler(broken, env=ENV, delete=delete, ask=Calls((200, "stopped")))
    with pytest.raises(SystemExit) as stopped:
        handle(signal.SIGTERM, None)
    assert stopped.value.code == 0
    assert delete.calls == [("123", "fake-container-secret")]


def test_the_boot_alarm_is_ignored_and_disarmed_before_anything(monkeypatch):
    events = []
    monkeypatch.setattr(self_destruct._signals, "ITIMER_REAL", 0, raising=False)
    monkeypatch.setattr(self_destruct._signals, "SIGALRM", 14, raising=False)
    monkeypatch.setattr(self_destruct._signals, "signal", lambda signum, handler: events.append(("ignore", signum, handler)))
    monkeypatch.setattr(self_destruct._signals, "setitimer", lambda which, seconds: events.append(("alarm", which, seconds)), raising=False)

    def ask(instance_id, key):
        events.append("ask")
        return 200, "stopped"

    handle = self_destruct.stop_handler(lambda line: None, env=ENV, delete=Calls(204), ask=ask)
    with pytest.raises(SystemExit):
        handle(signal.SIGTERM, None)
    assert events == [("ignore", 14, self_destruct._signals.SIG_IGN), ("alarm", 0, 0), "ask"]
    # A second TERM disarms again (harmless) and returns.
    assert handle(signal.SIGTERM, None) is None


def test_protocol_and_nesting_failures_of_the_answer():
    with pytest.raises(OSError) as error:
        self_destruct.intended_status_now("123", "k", opener=Opener(http.client.IncompleteRead(b"fake-container-secret")))
    assert str(error.value) == "network"
    deep = Response(200, b"[" * 200_000 + b"]" * 200_000)
    # A body that ended before its declared length is no answer, even when what came parses.
    short = Response(200, json.dumps({"instances": {"intended_status": "running"}}).encode())
    short.length = 40
    with pytest.raises(OSError):
        self_destruct.intended_status_now("123", "k", opener=Opener(short))
    assert self_destruct.intended_status_now("123", "k", opener=Opener(deep)) == (200, None)


def test_every_stop_line_passes_the_real_logger(tmp_path, monkeypatch):
    log = tmp_path / "worker.log"
    monkeypatch.setenv("SAM_LOG_FILE", str(log))
    cases = [({**ENV, "SAM_SELF_DESTRUCT_IDLE_S": "0"}, None, None), (ENV, (404, None), None), (ENV, (200, "running"), None),
             (ENV, (200, "stopped"), 204), (ENV, OSError("network"), OSError("network")), (ENV, (200, "stopped"), "slow")]
    monkeypatch.setattr(self_destruct, "STOP_DELETE_S", 0.1)
    slow = threading.Event()
    for env, answer, deleted in cases:
        delete = (lambda instance_id, key: slow.wait(5)) if deleted == "slow" else Calls(deleted)
        self_destruct.retire_on_stop(worker.log_marker, env=env, delete=delete, ask=Calls(answer))
    slow.set()
    lines = [line for line in log.read_text(encoding="utf-8").splitlines() if " stop " in line]
    assert lines == ["SAM_SELF_DESTRUCT stop skipped=disabled", "SAM_SELF_DESTRUCT stop skipped=gone", "SAM_SELF_DESTRUCT stop skipped=intended_running",
                     "SAM_SELF_DESTRUCT stop status=204 intended=stopped", "SAM_SELF_DESTRUCT stop status=network_error intended=unknown",
                     "SAM_SELF_DESTRUCT stop status=timeout intended=stopped"]


def test_main_puts_the_stop_deletion_on_term(tmp_path, monkeypatch):
    registered, made = [], []
    monkeypatch.setenv("SAM_LOG_FILE", str(tmp_path / "sam.log"))

    class Child:
        def __init__(self, argv):
            # The handler is in place before the model child starts (review 2026-12-04).
            assert registered == [(signal.SIGTERM, "term-handler")]

        def terminate(self):
            pass

        def wait(self, timeout):
            pass

    def stop_handler(log):
        made.append(log)
        return "term-handler"

    def refuse(config):
        raise SystemExit(0)

    monkeypatch.setattr(worker.subprocess, "Popen", Child)
    real_path = worker.Path

    def path(*parts):
        # ... and before the first log operation.
        assert registered == [(signal.SIGTERM, "term-handler")]
        return real_path(*parts)

    monkeypatch.setattr(worker, "Path", path)
    monkeypatch.setattr(worker, "stop_handler", stop_handler)
    monkeypatch.setattr(worker, "Worker", refuse)
    monkeypatch.setattr(worker.signal, "signal", lambda signum, handler: registered.append((signum, handler)))
    with pytest.raises(SystemExit):
        worker.main()
    assert registered == [(signal.SIGTERM, "term-handler")]
    assert made == [worker.log_marker]
    made[0]("SAM_SELF_DESTRUCT stop status=204")
    assert (tmp_path / "sam.log").read_text() == "SAM_SELF_DESTRUCT stop status=204\n"
