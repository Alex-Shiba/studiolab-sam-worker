"""One-shot idle retirement, independent of the encoder and testable offline."""

import asyncio
import json
import os
import re
import time
import urllib.error
import urllib.request
from urllib.parse import quote

import http.client
import signal as _signals
import threading

# A stop is answered within its grace: supervisor sends TERM to the whole PyWorker group and KILL 10 s later
# (base image pyworker.conf: stopasgroup=true, killasgroup=true, stopwaitsecs=10).
STOP_ASK_S = 3
STOP_DELETE_S = 4


async def delete_instance(instance_id, key):
    import aiohttp

    url = f"https://console.vast.ai/api/v0/instances/{quote(instance_id, safe='')}/"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as http:
            async with http.delete(url, headers={"Authorization": f"Bearer {key}"},
                                   allow_redirects=False) as response:
                return response.status
    except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
        # Exception messages can contain credentials or URLs; discard them.
        raise OSError("network") from None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The key goes to the console address only: a redirect is answered with its own status, never followed."""

    def redirect_request(self, *args, **kwargs):
        return None


def _call_now(method, instance_id, key, timeout, opener):
    """One synchronous call about this instance, for a signal handler (no event loop to rely on there): the status and, for a GET,
    at most a megabyte of the body. A failure is OSError("network") with no message: it could carry the address or the key.
    `timeout` bounds each socket operation only; `_within` bounds the whole call."""
    request = urllib.request.Request(
        f"https://console.vast.ai/api/v0/instances/{quote(instance_id, safe='')}/",
        method=method, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    try:
        with (opener or urllib.request.build_opener(_NoRedirect)).open(request, timeout=timeout) as response:
            if method != "GET":
                return response.status, b""
            body = response.read(1_000_001)
            # A body that ended before its Content-Length is not an answer (review 2026-12-04): http.client does not say so on read(n).
            if getattr(response, "length", None):
                raise OSError("short body")
            return response.status, body
    except urllib.error.HTTPError as error:
        status = error.code
        error.close()
        return status, b""
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
        raise OSError("network") from None


def delete_instance_now(instance_id, key, timeout=STOP_DELETE_S, opener=None):
    """The same DELETE as above, synchronous: its status."""
    return _call_now("DELETE", instance_id, key, timeout, opener)[0]


def intended_status_now(instance_id, key, timeout=STOP_ASK_S, opener=None):
    """What Vast wants of this instance now: (HTTP status, `intended_status` such as "running" or "stopped", or None if unreadable)."""
    status, raw = _call_now("GET", instance_id, key, timeout, opener)
    try:
        body = json.loads(raw) if 0 < len(raw) <= 1_000_000 else None
    except (ValueError, RecursionError):
        body = None
    record = body.get("instances", body) if isinstance(body, dict) else None
    if isinstance(record, list):
        record = record[0] if len(record) == 1 else None
    wanted = record.get("intended_status") if isinstance(record, dict) else None
    return status, wanted if isinstance(wanted, str) and re.fullmatch(r"[a-z_]{1,20}", wanted) else None


def _within(seconds, call):
    """`call()`'s result within `seconds` of wall-clock time, DNS, TLS and a body that trickles in included; past it, or on any
    failure, OSError("network"); past it, TimeoutError. The call runs on a daemon thread: one still running when time is up dies with
    the process, or completes first (a late DELETE still reaches the end the handler decided on)."""
    outcome = {}

    def run():
        try:
            outcome["value"] = call()
        except BaseException:
            outcome["failed"] = True

    thread = threading.Thread(target=run, name="stop-call", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError("timeout")
    if "value" not in outcome:
        raise OSError("network")
    return outcome["value"]


def _say(log, line):
    """A marker that cannot be written (a full disk, a closed pipe: `tee` gets the same TERM) never stops the stop."""
    try:
        log(line)
    except Exception:
        pass


def retire_on_stop(log, *, env=None, delete=delete_instance_now, ask=intended_status_now):
    """
    Vast stops an instance (it does not destroy it) once its endpoint has had no request for `inactivity_timeout`. A worker that
    finished booting after the studio had stopped waiting is stopped before the idle deletion can run, and the stopped instance
    stays on the account: its disk is billed, and the next wake may restart it on a host whose GPU is taken (2026-11-27: the
    precise-selection worker on an RTX 5060 Ti stayed so for a week). So the container's stop deletes it. Vast's own restart of
    the instance (it restarts a worker whose health fails after a success) and a local `supervisorctl` stop send the same TERM:
    those keep `intended_status` "running" and keep the machine with its downloaded models. One question and one DELETE, each
    bounded in wall-clock time (STOP_ASK_S, STOP_DELETE_S) within the stop's grace; an unreadable answer deletes (a billed stopped
    machine is the worse outcome). `SAM_SELF_DESTRUCT_IDLE_S=0` keeps the machine.
    """
    env = os.environ if env is None else env
    try:
        disabled = float(env.get("SAM_SELF_DESTRUCT_IDLE_S", "540")) == 0
    except ValueError:
        disabled = False
    instance_id, key = env.get("CONTAINER_ID"), env.get("CONTAINER_API_KEY")
    skipped = ("disabled" if disabled else "no_container_key" if not key
               else "no_container_id" if not instance_id else None)
    if skipped:
        _say(log, f"SAM_SELF_DESTRUCT stop skipped={skipped}")
        return
    try:
        status, wanted = _within(STOP_ASK_S, lambda: ask(instance_id, key))
    except Exception:
        status, wanted = None, None
    if status == 404:
        _say(log, "SAM_SELF_DESTRUCT stop skipped=gone")
        return
    if wanted == "running":
        _say(log, "SAM_SELF_DESTRUCT stop skipped=intended_running")
        return
    try:
        status = _within(STOP_DELETE_S, lambda: delete(instance_id, key))
    except TimeoutError:
        status = "timeout"
    except Exception:
        status = "network_error"
    if not isinstance(status, int) and status != "timeout":
        status = "network_error"
    _say(log, f"SAM_SELF_DESTRUCT stop status={status} intended={wanted or 'unknown'}")


def stop_handler(log, *, env=None, delete=delete_instance_now, ask=intended_status_now):
    """The TERM handler of the worker's owner process: settle the instance once, then exit. The boot watchdog's alarm is disarmed
    first, so it cannot cut in and send the owner down its fatal path. A second TERM while the first is still at work returns at
    once, so it cannot cut those calls short."""
    fired = []

    def handle(signum=None, frame=None):
        # First of all: the boot watchdog's alarm is ignored (CPython looks a handler up when it dispatches, so a pending alarm is
        # dropped too) and disarmed, before it can raise inside this handler (review 2026-12-04).
        try:
            _signals.signal(_signals.SIGALRM, _signals.SIG_IGN)
        except (AttributeError, ValueError, OSError):
            pass
        try:
            _signals.setitimer(_signals.ITIMER_REAL, 0)
        except (AttributeError, ValueError, OSError):
            pass
        if fired:
            return
        fired.append(True)
        try:
            retire_on_stop(log, env=env, delete=delete, ask=ask)
        except Exception:
            pass
        raise SystemExit(0)

    return handle

class IdleRetirement:
    def __init__(self, log, *, env=None, clock=time.monotonic,
                 delete=delete_instance, sleep=asyncio.sleep):
        env = os.environ if env is None else env
        self.threshold = float(env.get("SAM_SELF_DESTRUCT_IDLE_S", "540"))
        self.instance_id = env.get("CONTAINER_ID")
        self.key = env.get("CONTAINER_API_KEY")
        self.clock, self.delete, self.sleep, self.log = clock, delete, sleep, log
        self.last_activity = clock()
        self.in_flight = 0
        self.done = False

    def request_started(self):
        self.in_flight += 1
        self.last_activity = self.clock()

    def request_finished(self):
        self.in_flight -= 1
        self.last_activity = self.clock()

    async def check(self):
        if self.done:
            return
        reason = None
        if self.threshold == 0:
            reason = "disabled"
        elif not self.key:
            reason = "no_container_key"
        elif not self.instance_id:
            reason = "no_container_id"
        if reason:
            self.done = True
            self.log(f"SAM_SELF_DESTRUCT skipped={reason}")
            return
        idle = self.clock() - self.last_activity
        if self.in_flight or idle < self.threshold:
            return
        # Commit once, before yielding: later activity cannot undo retirement.
        self.done = True
        for attempt in range(4):  # Initial call plus at most three retries.
            try:
                status = await self.delete(self.instance_id, self.key)
            except (OSError, asyncio.TimeoutError):
                status = "network_error"
            self.log(f"SAM_SELF_DESTRUCT idle={int(idle)} status={status}")
            if status != "network_error" and not 500 <= status <= 599:
                return
            if attempt < 3:
                await self.sleep(30)

    async def run(self):
        while not self.done:
            await self.check()
            if not self.done:
                await self.sleep(15)
