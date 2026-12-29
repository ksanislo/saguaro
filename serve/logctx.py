"""Logging for a server that runs several conversations at once: when, which request, which conversation, which client.

- Every line the server prints, and every line of the engine's log, starts with the date and time ("log_time" in the
  config, default on; SAGUARO_LOG_TIME=0 turns it off).  A line printed for a request also names it, its conversation
  and its slot: `2026-10-22 15:41:07 [req 3f9a conv 7c21b0 slot 4] [saguaro] done: ...`.
- The conversation key is a hash of the prompt up to the first assistant turn (the system prompt and the first user
  message), the same for every turn of one conversation.  No prompt text is logged.
- The client: its address from X-Forwarded-For when the connection comes from a proxy listed in "trusted_proxies"
  (none by default), the kind of client from its User-Agent, and a short fingerprint of its API key (never the key).
- "event_log" (a folder): one JSON line per finished request and per conversation parked or restored, in a file per day
  (<model>-YYYY-MM-DD.jsonl), kept "event_log_days" days (30).
- The run's log file (the config's "log") has a size cap (PLAN-log-size-145): at "log_max_mb" (default 100, 0 = no
  limit) it moves to <name>.log.1 - one older file kept - and a new file starts, between whole lines and without
  stopping the engine (RotatingLog / open_log below; an existing big log moves once at the next start).
"""
from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import os
import re
import struct
import threading
import time

ENABLED = os.environ.get("SAGUARO_LOG_TIME", "1") != "0"
_CTX = threading.local()
_STAMP = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)? ")


def stamp(ms: bool = False) -> str:
    t = time.time()
    s = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
    return s + ".%03d" % int((t % 1) * 1000) if ms else s


def unstamp(line: str) -> str:
    """A log line without the time in front (for the readers that look at how a line starts)."""
    return _STAMP.sub("", line, count=1)


# ---- the request a thread works for -------------------------------------------------------------------------------

def begin(req: str, conv: str | None) -> None:
    _CTX.req, _CTX.conv, _CTX.slot = req, conv, None


def set_slot(slot: int | None) -> None:
    if getattr(_CTX, "req", None) is not None:
        _CTX.slot = slot


def set_client(client: dict | None) -> None:
    _CTX.client = client


def end() -> None:
    _CTX.req = _CTX.conv = _CTX.slot = None


def current() -> dict:
    return {"req": getattr(_CTX, "req", None), "conv": getattr(_CTX, "conv", None),
            "slot": getattr(_CTX, "slot", None), "client": getattr(_CTX, "client", None)}


def tags() -> str:
    req = getattr(_CTX, "req", None)
    if req is None:
        return ""
    t = f"req {req}"
    conv = getattr(_CTX, "conv", None)
    if conv:
        t += f" conv {conv}"
    slot = getattr(_CTX, "slot", None)
    if slot is not None:
        t += f" slot {slot}"
    return f"[{t}] "


# ---- timestamped streams ------------------------------------------------------------------------------------------

class StampedStream:
    """A text stream whose lines start with the time and the writing thread's request tags.  A line is written whole
    when it ends (print() writes its text and its newline separately; other threads' lines never land in between)."""

    def __init__(self, out):
        self._out = out
        self._lock = threading.Lock()
        self._buf = threading.local()

    def write(self, s: str) -> int:
        buf = getattr(self._buf, "text", "") + s
        if "\n" in buf:
            *lines, buf = buf.split("\n")
            head = stamp() + " " + tags()
            with self._lock:
                self._out.write("".join(head + ln + "\n" for ln in lines))
        self._buf.text = buf
        return len(s)

    def flush(self) -> None:
        with self._lock:
            self._out.flush()

    def __getattr__(self, name):
        return getattr(self._out, name)


class StampedLog:
    """The engine's log file: every line with the time, to the millisecond (the engine's own lines come through a pipe,
    copy_lines; the server's lines into the same file through write)."""

    def __init__(self, f):
        self._f = f
        self._lock = threading.Lock()

    def write(self, s: str) -> int:
        lines = s.splitlines(keepends=True)
        head = stamp(ms=True) + " "
        with self._lock:
            for ln in lines:
                self._f.write(head + ln if ln.strip() else ln)
        return len(s)

    def flush(self) -> None:
        with self._lock:
            self._f.flush()

    def close(self) -> None:
        with self._lock:
            self._f.close()

    @property
    def closed(self) -> bool:
        return self._f.closed


def copy_lines(stream, log: StampedLog) -> None:
    """A thread: the engine's stderr into its log, line by line.  Never stops reading while the engine runs (a full
    pipe would stop the engine); a closed log only drops the lines."""
    for line in iter(stream.readline, ""):
        try:
            log.write(line)
            log.flush()
        except (OSError, ValueError):
            pass


def copy_bytes(stream, log) -> None:
    """A thread: a binary stream's lines into a log - the model host's stderr, the binary twin of copy_lines above
    (its lines are the "saguaro-model: ..." the crash page reads back).  The same rule: never stops reading while the
    child runs (a full pipe would stop it); a closed log only drops the bytes.  Lines, not raw chunks: a 64 KiB chunk
    can end mid-line and the server's tee - a second writer on the same handle - can land between the chunks and
    split the line in the log (REVIEW-RESULT-log-size-145 finding 5).  The host's pipe is raw (it runs with bufsize=0)
    and a raw FileIO's readline is a syscall per byte, so the stream is buffered here for readline's sake."""
    reader = stream if isinstance(stream, io.BufferedReader) else io.BufferedReader(stream)
    for line in iter(reader.readline, b""):
        try:
            log.write(line)
            log.flush()
        except (OSError, ValueError):
            pass


# ---- the run's log file, capped (PLAN-log-size-145) ------------------------------------------------------------------

LOG_MAX_BYTES_DEFAULT = 100 << 20        # 100 MiB: the config's "log_max_mb" default
_log_limit = LOG_MAX_BYTES_DEFAULT


def set_log_limit(max_mb) -> None:
    """The config's "log_max_mb" in MiB (serve/server.py's main, before the first handle opens): the log's size cap.
    0 = no limit; an unreadable value keeps the default."""
    global _log_limit
    try:
        v = LOG_MAX_BYTES_DEFAULT >> 20 if max_mb is None or str(max_mb).strip() == "" else int(max_mb)
    except (TypeError, ValueError):
        v = LOG_MAX_BYTES_DEFAULT >> 20
    _log_limit = max(0, v) << 20


def log_limit() -> int:
    """The log's size cap in bytes (0 = no limit)."""
    return _log_limit


class RotatingLog:
    """The run's log file with a size cap: at `max_bytes` the file moves to <name>.log.1 (one older file kept - the
    move replaces what it finds) and a new file of the same name starts.  The writers hold THIS object, not the
    file's descriptor: the move happens between whole writes under the lock, so no line is lost or torn, and the
    engine's own output (whose stderr a pump thread writes here, never an inherited descriptor) goes on into the new
    file.  An existing log past the cap moves once, at the next start (never deleted).  A write after close() reopens
    the file: one handle outlives the engine stops that close it (the server's tee, the next start).  max_bytes = 0:
    no limit, no move."""

    def __init__(self, path: str, max_bytes: int):
        self.path = os.path.abspath(path)
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._f = None
        self._size = 0
        self._open()

    def _open(self) -> None:
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if self.max_bytes > 0:
            try:
                if os.path.getsize(self.path) > self.max_bytes:
                    os.replace(self.path, self.path + ".1")   # an existing big log: moved once here, never deleted
            except OSError:
                pass
        self._f = open(self.path, "ab")
        self._size = self._f.tell()

    def _rotate(self) -> None:
        try:
            self._f.flush()
        finally:
            self._f.close()
        try:
            os.replace(self.path, self.path + ".1")           # the whole old file, lines and all, becomes .log.1
        except OSError:
            self._open()                                      # could not move it: the log goes on in place
            return
        self._open()

    def write(self, s) -> int:
        data = s.encode("utf-8", "replace") if isinstance(s, str) else bytes(s)
        with self._lock:
            if self._f.closed:
                self._open()
            if self.max_bytes > 0 and self._size >= self.max_bytes:
                self._rotate()
            self._f.write(data)
            self._size += len(data)
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.flush()

    def close(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.flush()
                self._f.close()

    def reopen(self) -> None:
        """The file (or its folder) was deleted since the last open (#2334: a start or a restart recreates a log
        folder that is gone): recreate both and go on with THIS handle - the registry's one handle per path outlives
        the deletion, the cap is still counted once, and the writers that hold this object write the new file's
        lines (a descriptor inherited by a child never sees them - the pump writes here)."""
        with self._lock:
            if not self._f.closed:
                try:
                    self._f.close()
                except OSError:
                    pass
            self._size = 0
            self._open()

    def fileno(self) -> int:
        return self._f.fileno()

    @property
    def closed(self) -> bool:
        return self._f.closed


_ROTATING: dict[str, RotatingLog] = {}
_REGISTRY_LOCK = threading.Lock()


def open_log(path: str, max_bytes: int | None = None) -> RotatingLog:
    """The run's log file as ONE capped handle per path for this process (the server's tee, the engine driver, the
    vision encoder and the model host all append to the config's "log"): every writer of the path shares the object,
    so the size is counted once and the move never happens under another writer's feet.  max_bytes defaults to
    log_limit() (the config's "log_max_mb")."""
    if max_bytes is None:
        max_bytes = _log_limit
    key = os.path.abspath(path)
    with _REGISTRY_LOCK:
        cur = _ROTATING.get(key)
        if cur is not None and cur.max_bytes == max_bytes:
            # (#2334: a start or a restart recreates a log folder that was deleted from under it - the registry's
            # one handle outlives that, so when the file on disk is gone the handle recreates it rather than hand
            # back a descriptor to a deleted inode, which is what made the restart's getsize(log) fail)
            if not os.path.exists(key):
                cur.reopen()
            return cur
        rl = RotatingLog(key, max_bytes)
        _ROTATING[key] = rl
        return rl


def needs_pipe(handle) -> bool:
    """True when a child's stderr must go through a pump thread into `handle` rather than inherit its descriptor:
    a capped RotatingLog moves the file out from under an inherited descriptor (the child would go on writing the
    moved file), so its lines are read and written here instead (qfn_engine's piped mode, PLAN-log-size-145)."""
    return isinstance(handle, RotatingLog) and handle.max_bytes > 0


# ---- the conversation and the client ------------------------------------------------------------------------------

def conv_key(ids: list[int], assistant: list[int] | None) -> str | None:
    """The same short key for every turn of one conversation: the prompt up to its first assistant turn."""
    if not ids:
        return None
    end = min(len(ids), 2048)
    if assistant:
        n = len(assistant)
        for i in range(len(ids) - n + 1):
            if ids[i:i + n] == assistant:
                end = i
                break
    return hashlib.sha1(struct.pack(f"<{end}i", *ids[:end])).hexdigest()[:6] if end else None


def trusted_nets(spec) -> list:
    """The proxies whose X-Forwarded-For is believed: addresses or networks (config "trusted_proxies")."""
    if not spec:
        return []
    items = spec if isinstance(spec, list) else str(spec).split(",")
    nets = []
    for s in items:
        s = str(s).strip()
        if s:
            nets.append(ipaddress.ip_network(s, strict=False))   # a bad entry stops the start (ValueError)
    return nets


def _trusted(addr: str, nets: list) -> bool:
    try:
        ip = ipaddress.ip_address(addr.strip().removeprefix("::ffff:"))
    except ValueError:
        return False
    return any(ip in n for n in nets)


def client_ip(peer: str, forwarded: str | None, nets: list) -> str:
    """The client's address: from the right of X-Forwarded-For, past every trusted proxy (an address a client wrote in
    the header itself is left of the first untrusted hop and never taken); the connection's own address otherwise."""
    if not nets or not forwarded or not _trusted(peer, nets):
        return peer
    hops = [h.strip() for h in forwarded.split(",") if h.strip()]
    for h in reversed(hops):
        if not _trusted(h, nets):
            return h
    return hops[0] if hops else peer


def client_kind(agent: str | None, referer: str | None) -> str:
    a = (agent or "").lower()
    if "opencode" in a:
        return "opencode"
    if "claude-cli" in a or "claude-code" in a:
        return "claude-code"
    if "mozilla" in a:       # through llama-swap: Strata's page is under /upstream/<model>/, llama-swap's own under /ui
        r = referer or ""
        return "strata-web" if "/upstream/" in r else "llama-swap-ui" if "/ui" in r else "browser"
    if a.startswith(("curl", "python", "wget", "go-http")):
        return a.split("/")[0]
    return a.split("/")[0][:24] if a else "unknown"


def key_print(auth: str | None) -> str | None:
    """Which API key, without the key: the first 6 hex of its SHA-256."""
    if not auth:
        return None
    key = auth.split(None, 1)[1] if " " in auth else auth
    return hashlib.sha256(key.encode()).hexdigest()[:6] if key else None


# ---- the event file -----------------------------------------------------------------------------------------------

class EventLog:
    """One JSON line per event in <folder>/<model>-YYYY-MM-DD.jsonl; files older than `days` go at the day's first."""

    def __init__(self, folder: str, model: str, days: int = 30):
        self.folder, self.days = folder, max(1, int(days))
        self.model = re.sub(r"[^A-Za-z0-9._-]+", "_", model or "model")
        self._lock = threading.Lock()
        self._day = None
        self._f = None
        os.makedirs(folder, exist_ok=True)

    def _file(self):
        day = time.strftime("%Y-%m-%d")
        if day != self._day:
            if self._f is not None:
                self._f.close()
            self._day = day
            self._f = open(os.path.join(self.folder, f"{self.model}-{day}.jsonl"), "a", encoding="utf-8")
            self._prune()
        return self._f

    def _prune(self) -> None:
        cutoff = time.time() - self.days * 86400
        for name in os.listdir(self.folder):
            if name.startswith(self.model + "-") and name.endswith(".jsonl"):
                p = os.path.join(self.folder, name)
                try:
                    if os.path.getmtime(p) < cutoff:
                        os.remove(p)
                except OSError:
                    pass

    def write(self, kind: str, /, **fields) -> None:
        """Never raises: a log is no reason for the caller (the engine's output reader, a request) to stop."""
        try:
            rec = {"ts": stamp(ms=True), "ev": kind, **{k: v for k, v in fields.items() if v is not None}}
            line = json.dumps(rec, separators=(",", ":"), default=str) + "\n"
            with self._lock:
                f = self._file()
                f.write(line)
                f.flush()
        except Exception:  # noqa: BLE001
            pass
