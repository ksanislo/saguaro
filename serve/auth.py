"""serve/auth.py - the server's key checks and the per-key cap line, out of serve/server.py
(PLAN-p11-server-split-b; ref/ARCH-16-server-split.md's serve/auth.py line).

The checks the server's routes make of a request's API key, as functions: `check_key` (the door -
the Authorization: Bearer / x-api-key key against the config's key entries, compared in constant
time, as ever), `response_owner` (the /v1/responses owner: "public" when no key is set, else the
key's hash - the store is per-owner and the key itself never rides a response), `manage_local_only`
(the manage rule's this-PC half: which addresses may download, delete or switch models when the
server has no key set), and `note_priority_cap` (the one line per key for the whole run when a
request is held to its key's ceiling).  serve/server.py's handler methods and
Service._note_priority_cap are the thin delegators - move-only, no behaviour changed: every route
keeps exactly today's key/admin checks (serve/test_route_auth.py pins the route table's auth
requirements).

FairLock stays serve/server.py's (the plan's note: P5 replaces it), and so do the key's parsers
(key_entries / key_list - the checks here take the parsed entries) and the loading handler's own
check: this module is the running handler's checks, not every mention of a key.

`manage_level` / `manage_allows` (PLAN-serve-key-rights-145 part 1) are the key's rights for managing
models: an entry's "manage" field is "none", "load" or "all" (or absent - today's rights, every
management route).  serve/server.py's key_entries validates the field at startup; the handler's
_manage_need asks manage_allows and refuses with a 403 when a key lacks the right a route needs.

`resolve_api_key` (PLAN-switch-direct-145 item 1) is the one rule for which key a start runs with -
--api-key's value, then $SAGUARO_API_KEY, then the config's - used by serve/server.py's main and by
saguaro.py's start text, so the two never disagree (1.4.4: the start text warned "no API key" after a
switch while the environment's key was active and every route answered 401 without it).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os


def resolve_api_key(given, cfg) -> str | list:
    """The key a start runs with, in the server's own order: --api-key's value, then $SAGUARO_API_KEY (the
    server's --api-key default reads it), then the config's "api_key".  One rule for serve/server.py's
    main and saguaro.py's start text (PLAN-switch-direct-145 item 1).  Returns the key itself - callers
    decide what to say about it, and none prints it or a part of it."""
    if given:
        return given
    from_env = os.environ.get("SAGUARO_API_KEY", "")
    if from_env:
        return from_env
    return (cfg or {}).get("api_key") or ""


def first_key(given, cfg) -> str:
    """One plain key of those a start runs with ("" = none): for saguaro.py's start text and its screen, which reads
    /metrics with it.  The same order as the server: the flag, $SAGUARO_API_KEY, the key file, the config's.  A key
    file that cannot be read gives "" here; the server says why and does not start."""
    path = os.environ.get("SAGUARO_API_KEY_FILE")
    if path:
        try:
            with open(path, encoding="utf-8-sig") as f:
                cfg = {"api_key": json.load(f)}
        except (OSError, ValueError, RecursionError):
            cfg = {}
    value = resolve_api_key(given, cfg)
    for k in value if isinstance(value, list) else str(value).split(","):
        k = k.get("key") if isinstance(k, dict) else k
        if isinstance(k, str) and k.strip():
            return k.strip()
    return ""


# the three rights a key entry's "manage" may name, weakest first (PLAN-serve-key-rights-145)
MANAGE_LEVELS = ("none", "load", "all")


def check_key(headers, entries):
    """The entry whose key let the request in, or None: the Authorization: Bearer <key> or the
    x-api-key header against the config's key entries (key_entries' shape), compared in constant
    time, as ever.  The entry may carry a priority and a name (1.2.5) - the handler stamps them in
    (_priority_header), and the ceiling caps the request (check_request)."""
    auth = headers.get("Authorization", "")
    given = auth[7:].strip() if auth.lower().startswith("bearer ") else headers.get("x-api-key", "")
    if given:
        for e in entries:
            if hmac.compare_digest(given.encode(), e["key"].encode()):
                return e
    return None


def manage_level(entry):
    """The entry's "manage" right (PLAN-serve-key-rights-145): "none", "load" or "all", or None when the
    entry carries no "manage" field - today's rights, every management route.  serve/server.py's key_entries
    validates the field at startup (a bad value is a startup error naming the entry, never the key)."""
    return (entry or {}).get("manage")


def manage_allows(entry, need) -> bool:
    """Whether a key entry may do a management action of level `need` - "load" (load, unload, switch) or
    "all" (download, delete, settings too).  An entry with no "manage" field keeps today's rights (allowed),
    and so does "all"; "load" allows "load" but not "all"; "none" allows nothing.  With no key set the
    handler never asks (there is no entry), so this is only reached for a request that presented a key."""
    lvl = manage_level(entry)
    if lvl is None or lvl == "all":
        return True
    return lvl == need


def response_owner(headers, has_key):
    """The /v1/responses owner a request belongs to: "public" when the server has no key set, else
    the sha256 of the key it presented.  (A keyless request with a key set gets the empty key's
    hash - the door's 401 is the handler's _authorized, not this.)"""
    if not has_key:
        return "public"
    auth = headers.get("Authorization", "")
    given = auth[7:].strip() if auth.lower().startswith("bearer ") else headers.get("x-api-key", "")
    return hashlib.sha256(given.encode()).hexdigest()


def manage_local_only(ip) -> bool:
    """Whether a client at `ip` is this PC - the only one that may manage models (pull, delete,
    switch) when the server has no API key set: nobody else on the network may download or delete
    models."""
    return ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1")


def note_priority_cap(svc, label, asked, cap, what="priority"):
    """A request held to its key's ceiling (1.2.5): one line per key for the whole run, naming the key and the
    level it was kept to - never the key itself (`label` is the key's name, or a short hash when it has none).
    `what` (W3): "priority" for a request's own level, "conversation priority" for the Monitor's control on a
    conversation - the same rule and the same once-per-key line, said about the right thing."""
    from serve.server import PRIORITY_NAMES      # (it stays serve/server.py's; lazy: it imports this module)
    if label is None or label in svc._cap_said:
        return
    svc._cap_said.add(label)
    print(f"[saguaro] key '{label}': {what} {PRIORITY_NAMES[asked]} asked, {PRIORITY_NAMES[cap]} allowed",
          flush=True)
