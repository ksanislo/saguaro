"""serve/test_route_auth.py - the route table's auth requirements, pinned (PLAN-p11-server-split-b).

Every route the server answers, and what it takes to reach it: the API key's door (Authorization:
Bearer or x-api-key, when the server has a key set - serve/server.py's Handler._authorized), the
open routes (the web app, /health - no key), the model management gate (a key, or this PC - the
_mapi_gate's manage rule), the own-page checks (application/json, no foreign Origin) and the
CSRF door (do_POST / do_DELETE's foreign-Origin refusal).

The table is walked three ways:
  * with a key set - every keyed route answers 401 (serve/errors.py's ERR-3 envelope) to a request
    without one, every open route answers without it;
  * with a key set and the right key - the safe routes pass the door (their traced statuses);
  * with NO key set - no route answers 401 (the key check says nothing when no key is configured).

The split's move-only commits (serve/admin.py and serve/auth.py out of serve/server.py) must keep
this file green untouched: every route keeps exactly today's key/admin checks.

No GPU, no engine, no pack, no network: a MockEngine behind serve.server.serve on 127.0.0.1, port
0.  Run: python -m unittest serve.test_route_auth -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The route table: (method, path, requirement, body, status_with_key, run_without_key, right).
#   requirement: "key" - the API key's door (401 without one while a key is set);
#                "open" - no key: answered to anyone.
#   body: the JSON body for POST/DELETE (None for GET/OPTIONS).
#   status_with_key: the exact status a correct key gets where the route's path is traced here;
#       None where the keyed request is not run (an SSE stream, a network call, a side effect) -
#       those rows still pin the keyless 401 on the keyed server.
#   run_without_key: False where the request must not run on the no-key server (it would start a
#       pull, reach the network, or run a full answer's pipeline twice over) - on that server the
#       rule walked is "no route answers 401".
#   right (PLAN-serve-key-rights-145 part 1): the key's "manage" level a route needs - "none" (a
#       read, a chat, or a request's own lifecycle: any valid key, even "manage": "none"), "load"
#       (load, unload, switch), or "all" (download, delete, settings too).  None for an open route
#       (no key, so no manage right).  Every keyed route declares one; test_every_keyed_route_has_a
#       _right and test_the_table_covers_the_server_routes keep the table complete, so a new managing
#       route without a row - or a row without a right - fails.
# The rows mirror serve/server.py's do_GET / do_POST / do_DELETE blocks (and the API
# table of docs/USING.md, which tools/test_api_doc.py matches against the code).
KEY = "route-table-key"
ROUTES = (
    # ---- GET -----------------------------------------------------------------------------
    ("GET", "/", "open", None, 200, True, None),
    ("GET", "/health", "open", None, 200, True, None),
    ("GET", "/fonts/outfit-latin-wght.woff2", "open", None, 200, True, None),
    ("GET", "/web", "open", None, None, True, None),                 # a 302 up to the page (urllib follows it)
    ("GET", "/web/app.css", "open", None, 200, True, None),
    ("OPTIONS", "/v1/chat/completions", "open", None, 403, True, None),   # the CORS preflight: no key; 403 with no cors_origins
    ("GET", "/models/sse", "key", None, None, False, "none"),         # an SSE stream: the keyless 401 only
    ("GET", "/api/tags", "key", None, None, True, "none"),            # a listing of this folder's configs
    ("GET", "/api/ps", "key", None, 200, True, "none"),
    ("GET", "/api/version", "key", None, 200, True, "none"),
    ("GET", "/api/catalog", "key", None, None, False, "none"),        # it reads the PC's cards: the keyless 401 only
    ("GET", "/api/pull/status", "key", None, 200, True, "none"),
    ("GET", "/v1/responses/no-such-response", "key", None, 404, True, "none"),
    ("GET", "/metrics", "key", None, 200, True, "none"),
    ("GET", "/metrics/turns", "key", None, 200, True, "none"),
    ("GET", "/metrics/prometheus", "key", None, 200, True, "none"),
    ("GET", "/settings", "key", None, 200, True, "none"),             # the read of the settings (the POST sets them)
    ("GET", "/mcp", "key", None, 200, True, "none"),
    ("GET", "/api/context", "key", None, 200, True, "none"),
    ("GET", "/api/thinking-budget", "key", None, 200, True, "none"),
    ("GET", "/api/port", "key", None, 200, True, "none"),
    ("GET", "/api/network", "key", None, 200, True, "none"),
    ("GET", "/api/turbo", "key", None, 200, True, "none"),
    ("GET", "/api/turbo/options", "key", None, 200, True, "none"),
    ("GET", "/api/quality", "key", None, 200, True, "none"),          # the Speed and accuracy page: read-only
    ("GET", "/api/models", "key", None, None, True, "none"),          # a listing of this folder's configs
    ("GET", "/api/savings", "key", None, 200, True, "none"),
    ("GET", "/api/update", "key", None, None, False, "none"),         # the network (GitHub): the keyless 401 only
    ("GET", "/api/report", "key", None, 200, True, "none"),
    ("GET", "/status", "key", None, 200, True, "none"),
    ("GET", "/capacity", "key", None, 200, True, "none"),                # the gateway's poll (PLAN-serve-capacity-145)
    ("GET", "/requests", "key", None, 200, True, "none"),                # (PLAN-request-list-145: the same poll)
    ("GET", "/v1/models", "key", None, 200, True, "none"),
    ("GET", "/models", "key", None, 200, True, "none"),
    ("GET", "/props", "key", None, 200, True, "none"),
    ("GET", "/slots", "key", None, 200, True, "none"),
    ("GET", "/v1/status", "key", None, 200, True, "none"),
    ("GET", "/v1/strata/stream", "key", None, 404, True, "none"),     # no ?id=: no such answer
    # ---- POST (the door: the key, then no foreign Origin) ----------------------------------
    ("POST", "/models/load", "key", {}, 200, True, "load"),           # the mock engine: "loaded"
    ("POST", "/models/unload", "key", {}, 400, True, "load"),         # the mock engine cannot unload
    ("POST", "/v1/responses/no-such-response/cancel", "key", {}, 404, True, "none"),
    ("POST", "/api/show", "key", {"model": "no-such-model-xyz"}, 404, True, "none"),
    ("POST", "/api/pull", "key", {"model": "no-such-model-xyz"}, None, False, "all"),   # it would pull: the keyless 401 only
    ("POST", "/api/pull/cancel", "key", {}, 200, True, "all"),        # nothing running: cancelled false
    ("POST", "/api/delete", "key", {"model": "no-such-model-xyz"}, 404, True, "all"),
    ("POST", "/api/chat", "key", {"model": "x", "messages": []}, None, False, "none"),   # the NDJSON stream: keyless 401 only
    ("POST", "/api/generate", "key", {"model": "x", "prompt": ""}, None, False, "none"),
    ("POST", "/settings", "key", {"defaults": {}}, None, False, "all"),   # it sets the shared defaults: keyless 401 only
    ("POST", "/v1/strata/cancel", "key", {"id": ""}, 200, True, "none"),
    ("POST", "/v1/cache/clear", "key", {}, 501, True, "none"),         # off without SAGUARO_CACHE_CLEAR_API=1
    ("POST", "/slots/auto?action=save", "key", {}, 501, True, "none"), # off without --slot-save-path
    ("POST", "/api/context", "key", {}, 400, True, "all"),            # no max_context: the 400 before any reload
    ("POST", "/api/conversations/no-such-conv/priority", "key", {"priority": "high"}, 404, True, "all"),
    ("POST", "/api/port", "key", {}, 400, True, "all"),               # no port: the 400 before any move
    ("POST", "/api/network", "key", {}, 400, True, "all"),            # neither allow nor priority_idle_s
    ("POST", "/api/thinking-budget", "key", {}, 400, True, "all"),    # no budget
    ("POST", "/api/update", "key", {}, None, False, "all"),           # the network: the keyless 401 only
    ("POST", "/api/turbo", "key", {"on": True}, None, False, "all"),  # it flips the button: keyless 401 only
    ("POST", "/api/turbo/options", "key", {}, None, False, "all"),    # it sets the live Turbo: keyless 401 only
    ("POST", "/api/models/settings", "key", {}, None, False, "all"),  # a config rewrite: keyless 401 only
    ("POST", "/api/models/switch", "key", {}, None, False, "load"),
    ("POST", "/api/models/delete", "key", {}, None, False, "all"),
    ("POST", "/api/models/leftovers", "key", {}, None, False, "all"),
    ("POST", "/api/savings/reset", "key", {}, 400, True, "all"),      # nothing is counted here
    ("POST", "/api/savings/prices", "key", {}, 400, True, "all"),
    ("POST", "/api/savings/live", "key", {}, 400, True, "all"),
    ("POST", "/api/tokens", "key", {"messages": [{"role": "user", "content": "hi"}]}, 200, True, "none"),
    ("POST", "/tokenize", "key", {"content": "hi"}, 200, True, "none"),
    ("POST", "/detokenize", "key", {"tokens": [1, 2]}, 200, True, "none"),
    ("POST", "/v1/chat/completions", "key", {"messages": [{"role": "user", "content": "hi"}], "stream": False},
     200, True, "none"),
    ("POST", "/v1/responses", "key", {"model": "x", "input": "hi"}, None, False, "none"),   # the full pipeline: keyless 401 only
    ("POST", "/v1/messages", "key", {"model": "x", "messages": []}, None, False, "none"),
    ("POST", "/v1/messages/count_tokens", "key", {"model": "x", "messages": [{"role": "user", "content": "hi"}]},
     200, True, "none"),                                             # Anthropic's counter: nothing runs, the count itself
    # ---- DELETE (the door: no foreign Origin first, then the key) --------------------------
    ("DELETE", "/v1/responses/no-such-response", "key", {}, 404, True, "none"),
    ("DELETE", "/api/delete", "key", {"model": "no-such-model-xyz"}, 404, True, "all"),
    ("DELETE", "/no-such-route", "key", {}, 404, True, "none"),       # the door, then the 404
)


class _ServerCase(unittest.TestCase):
    """A served Service on 127.0.0.1 with a MockEngine, for the table's walks."""

    api_key = None                      # the class sets it: set, or unset

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, ["hello there"])
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.api_key = cls.api_key if cls.api_key is not None else ""
        cls.svc.model_management = True          # the management routes reach their key gate, not a 404 first
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, method, path, body=None, key=None, headers=None):
        """One request; (status, the parsed JSON body or None).  No redirect following's surprises:
        the table's 302 (/web) is taken as it comes."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", "Bearer " + key)
        for name, value in (headers or {}).items():
            req.add_header(name, value)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read()
                try:
                    return r.status, json.loads(raw)
                except ValueError:
                    return r.status, None
        except urllib.error.HTTPError as e:
            with e:
                raw = e.read()
                try:
                    return e.code, json.loads(raw)
                except ValueError:
                    return e.code, None

    def keyed(self, path):
        return self.request("GET", path, key=KEY)


class RouteAuthWithKeySet(_ServerCase):
    """A key is set: the keyed routes refuse the keyless, the open ones do not."""

    api_key = KEY

    def test_every_keyed_route_refuses_a_keyless_request(self):
        for method, path, requirement, body, _with_key, _without, _right in ROUTES:
            if requirement != "key":
                continue
            status, err = self.request(method, path, body)
            self.assertEqual(status, 401, f"{method} {path}: {status} {err}")
            self.assertEqual(err["error"]["type"], "authentication_error", f"{method} {path}: {err}")
            self.assertEqual(err["error"]["saguaro_code"], "ERR-3", f"{method} {path}: {err}")

    def test_every_open_route_answers_without_a_key(self):
        for method, path, requirement, body, with_key, _without, _right in ROUTES:
            if requirement != "open":
                continue
            status, _err = self.request(method, path, body)
            self.assertNotEqual(status, 401, f"{method} {path}")
            if with_key is not None:
                self.assertEqual(status, with_key, f"{method} {path}")

    def test_the_key_passes_the_door_in_either_form(self):
        status, _body = self.request("GET", "/v1/models", key=KEY)          # Authorization: Bearer
        self.assertEqual(status, 200)
        status, _body = self.request("GET", "/v1/models",
                                     headers={"x-api-key": KEY})            # x-api-key
        self.assertEqual(status, 200)
        status, _err = self.request("GET", "/v1/models", key="wrong-key")
        self.assertEqual(status, 401)
        status, _err = self.request("GET", "/v1/models")
        self.assertEqual(status, 401)

    def test_the_keyed_routes_pass_with_the_key(self):
        for method, path, requirement, body, with_key, _without, _right in ROUTES:
            if requirement != "key" or with_key is None:
                continue
            status, _err = self.request(method, path, body, key=KEY)
            self.assertEqual(status, with_key, f"{method} {path}: {status} {_err}")

    def test_the_csrf_door(self):
        # a foreign Origin: refused before anything runs - on the POSTs after the key, on the
        # DELETEs before it (do_DELETE checks the Origin first), and never on a GET
        status, err = self.request("POST", "/tokenize", {"content": "hi"}, key=KEY,
                                   headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        self.assertEqual(err["error"]["type"], "permission_error")
        status, _err = self.request("DELETE", "/api/delete", {"model": "no-such-model-xyz"},
                                    headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)                          # no key at all: still the Origin's 403
        status, _err = self.request("GET", "/health", headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 200)                          # a GET has no CSRF door

    def test_the_own_page_check(self):
        # the settings routes take JSON only (a cross-site "simple" request cannot send it)
        status, _err = self.request("POST", "/api/context", None, key=KEY,
                                    headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        status, _err = self.request("POST", "/api/context", {}, key=KEY,
                                    headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)                          # the door first: the foreign Origin


class RouteAuthNoKeySet(_ServerCase):
    """No key is set: the key check says nothing - no route answers 401."""

    api_key = ""

    def test_no_route_answers_401_without_a_key_set(self):
        for method, path, _requirement, body, _with_key, without, _right in ROUTES:
            if not without:
                continue
            status, _err = self.request(method, path, body)
            self.assertNotEqual(status, 401, f"{method} {path} answered 401 with no key set")

    def test_management_is_this_pc_only_but_reachable_without_a_key(self):
        # the manage rule with no key configured: this PC may pull/delete/switch - the loopback
        # client here gets past the gate (a name nothing matches: the 404, not a refusal)
        status, _err = self.request("POST", "/api/delete", {"model": "no-such-model-xyz"})
        self.assertEqual(status, 404)


# -------------------------------------------------------------------------------------------- PLAN-serve-key-rights-145
# The concrete example paths the table uses -> the canonical templates tools/test_api_doc.py's
# extract_routes() reports for the same routes (the parameterised ones).  A new parameterised route
# family needs an entry here and a PREFIX_ROUTES entry in tools/test_api_doc.py - the same maintenance
# the docs map already asks for.
_CANON = {
    "/v1/responses/no-such-response": "/v1/responses/{id}",
    "/v1/responses/no-such-response/cancel": "/v1/responses/{id}/cancel",
    "/api/conversations/no-such-conv/priority": "/api/conversations/{id}/priority",
    "/slots/auto": "/slots/{id}",
    "/fonts/outfit-latin-wght.woff2": "/fonts/{name}",
    "/web/app.css": "/web/{name}",
}

# the loading handler's own routes (serve/server.py's LoadingHandler): while a model loads they answer
# 503-loading, and the running handler's table does not walk them - so they need no right here.
_LOADING_ONLY = {("POST", "/api/last-good/start"), ("POST", "/api/load-again")}


def _canon(path):
    p = path.split("?")[0].rstrip("/") or "/"
    return _CANON.get(p, p)


class RouteRightsTable(unittest.TestCase):
    """The table's completeness (PLAN-serve-key-rights-145 part 1): every keyed route declares the manage
    right it needs, and every route serve/server.py answers has a row - so a new managing route without one
    (or a row without a right) fails here."""

    def test_every_keyed_route_has_a_right(self):
        for method, path, requirement, _body, _wk, _wout, right in ROUTES:
            if requirement == "key":
                self.assertIn(right, ("none", "load", "all"), f"{method} {path}: a keyed route needs a right")
            else:
                self.assertIsNone(right, f"{method} {path}: an open route has no manage right")

    def test_the_table_covers_the_server_routes(self):
        from tools.test_api_doc import extract_routes       # (the same extraction the docs check uses)
        routes, unmapped = extract_routes()
        self.assertFalse(unmapped, f"unmapped route families (add a PREFIX_ROUTES entry): {unmapped}")
        table = {(m, _canon(p)) for m, p, _req, _b, _wk, _wout, _right in ROUTES}
        missing = [(m, p) for m, p, _n in routes if (m, p) not in table and (m, p) not in _LOADING_ONLY]
        self.assertFalse(
            missing,
            "routes serve/server.py answers with no row in this table (add one with its manage right): "
            + "; ".join(f"{m} {p}" for m, p in sorted(missing)))


class KeyManageParsing(unittest.TestCase):
    """key_entries' "manage" parsing (PLAN-serve-key-rights-145 part 1)."""

    def test_the_three_levels_parse_and_a_plain_entry_has_none(self):
        from serve.server import key_entries
        entries = key_entries([{"key": "a", "manage": "none"}, {"key": "b", "manage": "load"},
                               {"key": "c", "manage": "all"}, {"key": "d"}])
        self.assertEqual([e["manage"] for e in entries], ["none", "load", "all", None])

    def test_a_bad_manage_is_a_value_error_naming_the_entry_not_the_key(self):
        from serve.server import key_entries
        with self.assertRaises(ValueError) as cm:
            key_entries([{"key": "secret-key-value", "manage": "sometimes"}])
        msg = str(cm.exception)
        self.assertIn("api_key entry 1", msg)               # its place in the list
        self.assertNotIn("secret-key-value", msg)           # never the key


class ManageRights(_ServerCase):
    """The manage rights on the wire (PLAN-serve-key-rights-145 part 1): a key's "manage" level gates the
    managing routes - "none" reads and chats but may not manage, "load" may load/unload/switch but not
    download/delete/settings, "all" may do everything, and a key with no "manage" field keeps today's
    rights.  The mock engine answers on 127.0.0.1, port 0; no network, no card."""

    api_key = [
        {"key": "k-none", "manage": "none", "name": "reader"},
        {"key": "k-load", "manage": "load", "name": "loader"},
        {"key": "k-all", "manage": "all", "name": "admin"},
        {"key": "k-plain"},                                   # no "manage": today's rights
    ]

    # (method, path, body) - managing routes a "none"/"load" key is refused on before any side effect or
    # network call, so the refusal is all the test exercises.
    MANAGING = (
        ("POST", "/models/load", {}),
        ("POST", "/models/unload", {}),
        ("POST", "/settings", {"defaults": {}}),
        ("POST", "/api/context", {}),
        ("POST", "/api/turbo", {"on": True}),
        ("POST", "/api/pull", {"model": "no-such-model-xyz"}),
        ("POST", "/api/delete", {"model": "no-such-model-xyz"}),
        ("DELETE", "/api/delete", {"model": "no-such-model-xyz"}),
    )
    NEED = {("POST", "/models/load"): "load", ("POST", "/models/unload"): "load",
            ("POST", "/settings"): "all", ("POST", "/api/context"): "all", ("POST", "/api/turbo"): "all",
            ("POST", "/api/pull"): "all", ("POST", "/api/delete"): "all", ("DELETE", "/api/delete"): "all"}
    # the subset an "all"/plain key may reach without restarting the engine or touching the network
    ALL_SAFE = (("POST", "/models/load", {}), ("POST", "/models/unload", {}),
                ("POST", "/settings", {"defaults": {}}), ("POST", "/api/context", {}),
                ("POST", "/api/delete", {"model": "no-such-model-xyz"}))

    def test_a_none_key_is_refused_every_managing_route(self):
        for method, path, body in self.MANAGING:
            status, err = self.request(method, path, body, key="k-none")
            self.assertEqual(status, 403, f"{method} {path} with a none key: {status} {err}")
            self.assertEqual(err["error"]["type"], "permission_error", f"{method} {path}: {err}")
            self.assertEqual(err["error"]["saguaro_code"], "ERR-4", f"{method} {path}: {err}")

    def test_a_load_key_may_load_but_not_manage(self):
        for method, path, body in self.MANAGING:
            status, _err = self.request(method, path, body, key="k-load")
            if self.NEED[(method, path)] == "load":
                self.assertNotEqual(status, 403, f"{method} {path} with a load key should pass the gate: {status}")
            else:
                self.assertEqual(status, 403, f"{method} {path} needs all, a load key: {status}")

    def test_an_all_key_and_a_plain_key_may_manage(self):
        for key in ("k-all", "k-plain"):
            for method, path, body in self.ALL_SAFE:
                status, _err = self.request(method, path, body, key=key)
                self.assertNotEqual(status, 403, f"{method} {path} with {key}: {status}")

    def test_a_none_key_still_reads_and_chats(self):
        for method, path, body, want in (
                ("GET", "/v1/models", None, 200), ("GET", "/metrics", None, 200),
                ("GET", "/status", None, 200), ("GET", "/slots", None, 200),
                ("POST", "/tokenize", {"content": "hi"}, 200),
                ("POST", "/v1/chat/completions",
                 {"messages": [{"role": "user", "content": "hi"}], "stream": False}, 200)):
            status, _err = self.request(method, path, body, key="k-none")
            self.assertEqual(status, want, f"{method} {path} with a none key: {status} {_err}")


if __name__ == "__main__":
    unittest.main()