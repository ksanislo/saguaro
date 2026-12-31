"""fast-status-145: the status answers read a snapshot the server refreshes in the background.

The gateway polls /health, /status, /slots, /v1/models and /metrics while a model loads and while chats run, and
the contract (ref/CHOLLA-API.md) says they answer in under 200 ms in any state, from the last known values where
live ones are not at hand.  Measured before the fix (PLAN-fast-status-145): with a thread tokenizing a 1 MB
prompt, /health's p99 crossed 200 ms - the route itself held no lock and read no disk, it waited for the GIL
while pure-Python tokenization ran (scratch/fs145/stacks.txt).

This module is the server's half: StatusSnapshot keeps one dict a background thread recomputes from the Service's
payload methods - the very bodies the routes answer with, so the snapshot and the live route cannot drift - and
the routes read the last snapshot with no lock, no child process and no disk in the request (the build stamp is
read once, Service.engine_stamp; NVML is already the telemetry's background sampler).  A route that finds no
snapshot yet (the first fraction of a second) answers live, exactly as before.

Switch: SAGUARO_FAST_STATUS, on by default in the server program (0: every status answer is built live).
"""

from __future__ import annotations

import sys
import threading
import time

INTERVAL_S = 0.2       # the snapshot's age a status answer may carry: 5 refreshes a second
METRICS_EVERY = 5      # /metrics is the Monitor's page (a person watches it, rates move per second): refreshed
                       # once a second; the four fast bodies every interval.  Metrics is the heavy one (the
                       # conversation list, the history copy) and under a busy box its GIL time is worth less
                       # than the polls it costs (fast-status-145's measurement).


SWITCH_S = 0.001       # Python hands the interpreter from thread to thread every 5 ms; a status answer needs it many times.
                       # With 1 MB being tokenized beside it: 1 ms = 49 ms a typical answer, 122 the slowest (5 ms: 125 / 277)


class StatusSnapshot:
    """One dict of the status answers' bodies, refreshed in the background.

    The refresher swaps a finished dict in atomically (one attribute store), so a reader never blocks and never
    sees half a refresh; a slow refresh only delays the next one.  A refresh that raises keeps the previous dict
    and is logged once per kind, never once per interval.
    """

    def __init__(self, svc, interval: float = INTERVAL_S):
        self.svc = svc
        self.interval = interval
        self._snap: dict | None = None
        self._stop = threading.Event()
        self._failed = False

    def start(self) -> None:
        sys.setswitchinterval(min(sys.getswitchinterval(), SWITCH_S))
        self._thread = threading.Thread(target=self._loop, name="status-snapshot", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        n = 0
        while not self._stop.is_set():
            try:
                snap = dict(self._snap or {})          # carry the last one; the keys below are replaced wholesale
                snap.update(health=self.svc.health_payload(),
                            status=self.svc.status_payload(),
                            slots=self.svc.slots_payload(),
                            models=self.svc.models_payload())
                cap = getattr(self.svc, "capacity", None)
                try:
                    snap["capacity"] = cap() if cap else None
                except Exception:  # noqa: BLE001 - the other answers go on; the route builds this one live and logs it
                    snap["capacity"] = None
                if n % METRICS_EVERY == 0:
                    snap["metrics"] = self.svc.metrics()
                    listing = getattr(self.svc, "model_listing", None)
                    snap["listing"] = listing() if listing else None    # (it reads every config: not per request)
                self._snap = snap
                self._failed = False
            except Exception as e:  # noqa: BLE001 - a failed refresh keeps the last snapshot; never kill the thread
                if not self._failed:
                    self._failed = True
                    print(f"[saguaro] the status snapshot refresh failed ({e}); the last snapshot stands", flush=True)
            n += 1
            self._stop.wait(self.interval)

    def get(self) -> dict | None:
        """The last refreshed snapshot, or None before the first one lands (the route then answers live)."""
        return self._snap

    def stop(self) -> None:
        self._stop.set()