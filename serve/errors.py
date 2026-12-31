"""serve/errors.py - the server's one error contract (PLAN-p5-errors-envelope step 1; ref/SPEC-saguaro.md's ERR-*
table, ref/DECISIONS.md D-038).

The closed set: the error kinds the server may return, and nothing else.  ERR-8 (gpu_busy) is gone - a request that
finds the card busy WAITS with heartbeats, never refused (MEM-9, D-038, Ken 12-15); no request-time memory refusal
exists either (Ken 12-15/16): a claim whose allocation fails for memory is paused and answered when the memory
returns.  ERR-12 (config_invalid) and ERR-13 (cancel) are in the set but are not request answers: the first stops a
load (the Models page and the log show it), the second is the client's own disconnect.

One envelope: every error the server answers with is this shape - OpenAI-compatible (error.message, error.type,
error.code where the kind has one) plus the stable `saguaro_code` (ERR-1 .. ERR-14) that names the kind for a
client, a log line or a test that wants the server's own word and not a vendor's:

    {"error": {"message": "...", "type": "invalid_request_error",
               "code": "context_length_exceeded", "saguaro_code": "ERR-1"}}

`envelope()` builds it; `status_of()` / `retry_after_of()` give the kind's HTTP status (and ERR-7's Retry-After);
`from_exception()` is the one conversion of a raised error into the envelope (the old serve/server.py error_body).
Every error response and every raise-to-response conversion in serve/ goes through this module - tools/lint/
err_lint.py fails on an error body built outside it, and on a memory-refusal kind (EngineOutOfVram / EngineOutOfRam)
answered as a client error.

The kinds whose status a site must bend (a 413 body limit, a 415 content type, a 501 disabled feature, the engine's
own SERR categories) pass an explicit status to envelope() / _err(); the kind's own status is the default and the
closed set's word.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Kind:
    """One kind of the closed set: its stable code, its OpenAI-compatible fields, its HTTP status."""
    name: str                    # the set's own name (the key of KINDS)
    saguaro_code: str            # "ERR-1" .. "ERR-14" - stable, the client's handle on the kind
    type: str                    # the OpenAI-compatible error.type
    code: str | None             # the OpenAI-compatible error.code (None: the envelope carries no code)
    status: int | None           # the HTTP status (None: the kind is not a request answer)
    retry_after: int | None      # the Retry-After the kind's answers carry (ERR-7, ERR-14), in seconds
    request_time: bool           # whether the server may answer a request with it


# ERR-1: a request too long for the context (CTX-2) - refused, never truncated; OpenAI-compatible clients
# (opencode, pi-ai, OpenClaw) read the code and compact the conversation instead (#432).
CONTEXT_LENGTH_EXCEEDED = Kind("context_length_exceeded", "ERR-1", "invalid_request_error",
                               "context_length_exceeded", 400, None, True)
# ERR-2: bad body, schema or sampling, an undecodable picture, Turbo asked where it is not available, a feature
# the server answers 4xx for (a 413 body limit, a 415 content type, a 501 disabled feature are ERR-2 with the
# site's own status).
INVALID_REQUEST = Kind("invalid_request", "ERR-2", "invalid_request_error", None, 400, None, True)
# ERR-3: missing or wrong API key.
AUTHENTICATION = Kind("authentication", "ERR-3", "authentication_error", None, 401, None, True)
# ERR-4: the principal lacks the model / route / admin right; a page on another site (the CSRF refusal).
PERMISSION = Kind("permission", "ERR-4", "permission_error", None, 403, None, True)
# ERR-5: route, stored response, model - nothing by that name here.
NOT_FOUND = Kind("not_found", "ERR-5", "invalid_request_error", None, 404, None, True)
# ERR-6: an admin action against a busy state (unload while a request runs, a switch pinned or owned, a pull busy).
CONFLICT = Kind("conflict", "ERR-6", "invalid_request_error", None, 409, None, True)
# ERR-7: the engine is not answerable right now - starting, switching, restarting, stopped (the next request starts
# it), the server shutting down, the store busy - a 503 the client may retry; Retry-After says when to.  After
# LIFE-16's limit the cause is `device_reset_needed` (the message carries it; the kind stays ERR-7).  An engine
# that CRASHED before any output went out is ERR-14 (engine_crashed): the same 503, its own code.
MODEL_LOADING = Kind("model_loading", "ERR-7", "server_error", "model_loading", 503, 5, True)
# ERR-8 (gpu_busy) is REMOVED (D-038, Ken 12-15): such a request waits with heartbeats (MEM-9), never refused.
# ERR-9: the engine died after the output started - the stream's error event, or an error after the headers went.
ENGINE_FAULT = Kind("engine_fault", "ERR-9", "server_error", "engine_fault", 500, None, True)
# ERR-10: the client's own deadline ran out (SCHED-11: no server default deadline; X-Saguaro-Max-Wait / max_wait_s).
WAIT_EXPIRED = Kind("wait_expired", "ERR-10", "server_error", "wait_expired", 503, None, True)
# ERR-11: the explicit save/restore API (/slots): the folder is full (507) or the write / read failed (500).  The
# engine's SERR "memory" category answers 503 - the closed set's only retryable non-deadline 503 is ERR-7, so it
# travels as ERR-7 (flagged in REPORT-p5-errors-envelope.md: the SPEC has no kind of its own for it yet).
STORAGE_FULL = Kind("storage_full", "ERR-11", "server_error", "storage_full", 507, None, True)
STORAGE_ERROR = Kind("storage_error", "ERR-11", "server_error", "storage_error", 500, None, True)
# ERR-12: an unknown or invalid setting, a pin failure, a protocol/schema mismatch - the LOAD stops (CFG-1); the
# Models page and the log show the numbers.  Not a request answer.
CONFIG_INVALID = Kind("config_invalid", "ERR-12", "server_error", "config_invalid", None, None, False)
# ERR-13: the client disconnected - the server ends the answer, it does not answer.  Not a response.
CANCELLED = Kind("cancelled", "ERR-13", "server_error", "cancelled", None, None, False)
# ERR-14: the engine crashed - it died between or during requests, before any output went out (PLAN-serve-key-
# rights-145 part 4): the crash answers carried ERR-7, the same 503 with the same message and Retry-After; now the
# crash has a code of its own, so a client can tell a crash from a load.  A death mid-stream stays ERR-9
# (engine_fault); an engine stopped on purpose (idle unload, /models/unload) stays ERR-7.
ENGINE_CRASHED = Kind("engine_crashed", "ERR-14", "server_error", "engine_crashed", 503, 5, True)

KINDS = {k.name: k for k in (CONTEXT_LENGTH_EXCEEDED, INVALID_REQUEST, AUTHENTICATION, PERMISSION, NOT_FOUND,
                             CONFLICT, MODEL_LOADING, ENGINE_FAULT, WAIT_EXPIRED, STORAGE_FULL, STORAGE_ERROR,
                             CONFIG_INVALID, CANCELLED, ENGINE_CRASHED)}

# the OpenAI-compatible codes that name a kind (from_exception reads an exception's .code with them)
_BY_CODE = {k.code: k for k in KINDS.values() if k.code}
# the stable saguaro_codes that name a kind (stamp_started reads a built envelope's own saguaro_code with them,
# so a stream's error event - whose HTTP status is already out - is told its 5xx from the envelope alone)
_BY_SAGUARO_CODE = {}
for _k in KINDS.values():
    _BY_SAGUARO_CODE.setdefault(_k.saguaro_code, _k)


def kind_of(name_or_kind) -> Kind:
    """A kind by its name or the Kind itself; KeyError on anything else - the set is closed."""
    k = KINDS[name_or_kind] if isinstance(name_or_kind, str) else name_or_kind
    if not isinstance(k, Kind):
        raise KeyError(name_or_kind)
    return k


# PLAN-capacity-facts-145 step 5: the server's own layout - a log file, a config, a model file - never rides to a
# client in error text; the server's log keeps the full text.  A path here is a Windows drive (C:\... or C:/...),
# a UNC share (\\server\...), a home (~/... or ~\...), or a run that crosses a directory separator and ends in a
# short file extension (.log, .gguf, .json, ...).  An HTTP route (/v1/models, /capacity), a model name and a
# version string cross no separator into a file ending, so they are left alone.
_SAFE_PATH = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\|~[/\\])[^\s)\]},;]*"               # a drive, a UNC share or a home: a path by its start
    r"|[/\\]?(?:[\w.+-]+[/\\])+[\w.+-]*\.\w{1,8}(?![\w])"       # a run with a folder and a file's ending
)
_SEE_RE = re.compile(r"\(\s*see\s*\)\.?")                        # the "(see <log>)" a start failure leaves behind
_EMPTY_PAREN_RE = re.compile(r"\(\s*\)")                         # any parenthesis the path removal emptied
_SPACE_RE = re.compile(r"\s{2,}")


def safe_message(text) -> str:
    """Error text for an answer with any filesystem path taken out (PLAN-capacity-facts-145 step 5): the log, the
    config, the model file are the server's own layout and never reach a client - the server's log keeps the full
    text.  HTTP routes (/v1/models, /capacity), model names and version strings are not paths and stay.  A message
    that carries no path comes back exactly as it was."""
    s = str(text)
    cleaned = _SAFE_PATH.sub("", s)
    if cleaned == s:
        return s                                     # (no path in it: the message is sent byte for byte)
    cleaned = _SEE_RE.sub("", cleaned)
    cleaned = _EMPTY_PAREN_RE.sub("", cleaned)
    return _SPACE_RE.sub(" ", cleaned).strip()


def envelope(kind, message, **extra) -> dict:
    """The one error body: {"error": {message, type, code?, saguaro_code, **extra}}.  `extra` carries what a site's
    own answer adds (a published flag, the model being loaded) - never a field that replaces the kind's."""
    k = kind_of(kind)
    err = {"message": safe_message(message), "type": k.type}
    if k.code:
        err["code"] = k.code
    err["saguaro_code"] = k.saguaro_code
    err.update(extra)
    return {"error": err}


def status_of(kind, default_status: int | None = None) -> int:
    """The kind's HTTP status; `default_status` bends it where a site's contract says otherwise (the 413 body
    limit, the 415 content type, the 501 disabled feature, the engine's SERR categories).  A kind that is not a
    request answer (ERR-12, ERR-13) has no status to give."""
    k = kind_of(kind)
    if k.status is not None:
        return k.status
    if default_status is not None:
        return default_status
    raise ValueError(f"{k.saguaro_code} ({k.name}) is not a request answer and has no status")


def retry_after_of(kind) -> int | None:
    """The kind's Retry-After (ERR-7's, ERR-14's), in seconds, or None."""
    return kind_of(kind).retry_after


# request-facts-145 step 1 (CHOLLA-API "Errors"): the sizes a context_length_exceeded (ERR-1) carries beside the
# envelope, so a gateway can act on the refusal.  from_exception copies them off the exception when it carries
# them (serve.server.ContextOverflow); a value that is not known is LEFT OUT, never guessed.
_SIZES = ("prompt_tokens", "max_tokens", "limit")


def from_exception(e: BaseException, default=INVALID_REQUEST) -> dict:
    """The envelope for a raised error - the one conversion (the old serve/server.py error_body): an exception that
    names a kind (.kind) or an OpenAI code of the set (.code, as ContextOverflow's context_length_exceeded)
    answers with it; anything else is the `default` (ERR-2 for a request's own ValueError)."""
    k = getattr(e, "kind", None)
    if k is not None:
        kind = kind_of(k)
    else:
        kind = _BY_CODE.get(getattr(e, "code", None)) or kind_of(default)
    body = envelope(kind, e)
    if kind is CONTEXT_LENGTH_EXCEEDED:      # (the sizes belong to ERR-1 alone - never leaked onto another kind)
        for field in _SIZES:
            v = getattr(e, field, None)
            if v is not None:
                body["error"][field] = v
    return body


# request-facts-145 step 2 (CHOLLA-API "Errors"): "Every 5xx: started: false (no token of the prompt read, none
# written: another host may take it) | true. Unknown = true."  The fact rides the error body's own "error" object -
# the closed envelope's, or a stream's error event's (Anthropic's dialect carries its own there, the field the same).
# ONE place stamps it; the sites hand it the request's own state (serve.server's _request_started / the stat on the
# cancel the request shares with Service._answer).  `status` tells a 5xx for a JSON answer (the status going out);
# `kind` for a stream's error event, whose status is already out (200) and whose error is 5xx by its kind alone.
def stamp_started(body, status: int | None = None, kind=None, started=None) -> dict:
    """Stamp the "started" fact on an error body whose HTTP `status` is a 5xx, or whose error is a 5xx `kind`:
    false = no token of the prompt read, none written (another host may take it); true = it has; unknown (`started`
    None) = true, but false for model_loading (a switch, a load, held cards: the request never began).  A body with no "error" object, or a non-5xx one, comes back as it is - the field belongs to 5xx
    alone."""
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return body
    k = kind_of(kind) if kind is not None else None
    if k is None:
        k = _BY_SAGUARO_CODE.get(err.get("saguaro_code"))   # (the envelope's own kind - a stream's error event)
    is_5xx = ((status is not None and status >= 500)
              or (k is not None and k.status is not None and k.status >= 500))
    if is_5xx:
        if started is None:     # (a switch, a load, held cards: refused before the request began)
            started = k is not MODEL_LOADING
        err["started"] = bool(started)
    return body


class SaguaroError(RuntimeError):
    """An error the server raises as its own kind: `.kind` is the closed set's word for it, and every conversion of
    it to a response (from_exception, the handlers) answers with that kind's envelope and status.  The request
    flow's lifecycle errors (serve.server's EngineDied family, BadBody, ContextOverflow, LendTimeout) predate the
    set and stay where they are - every site that turns one into a response goes through this module."""

    def __init__(self, message: str, kind=INVALID_REQUEST, status: int | None = None):
        super().__init__(message)
        self.kind = kind_of(kind)
        self.status = status if status is not None else self.kind.status