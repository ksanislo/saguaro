"""serve/model_host.py - the server's driver for `saguaro-model`, the generic model host (PLAN-migration P4 item 3 /
MU-6; ref/ARCH-saguaro.md section 1's wire 3): a family with a Model (include/saguaro/model/model.hpp) served by
the host, over serve/engine_client.py's frame mode.

The engine protocol the Service drives (generate(ids, max_new, sampling, cancel) yielding token ids and None
heartbeats; `multi`, `max_context`, `last`, `info`) on top of the host's batch protocol - QFN's (wire/schema.toml):
every request is a bgen the HOST places (D-003), answered by bplace with its slot handle; the slot's frames
(batch_token, bq/bwait, brp, bra, bre, bdone) come back on that slot's queue.  A request that leaves early sends
bstop and drains to its bdone before the slot's queue is used again (QE's "STOP + drain to this slice's DONE").

A config selects it with "engine": "model-host" (or an exe named saguaro-model*); "family", "pack", "devices",
"numa", "p2p", "layout", "parallel", "max_context", "draft", "chunk", "session_dir", "resident", "keep" become the host's flags.
"tokenizer": "bytes" serves a pack without a tokenizer (the test packs): ByteIdTokenizer below.
"""
from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from pathlib import Path

from serve.engine_client import EngineClient, _read_frame

__all__ = ["ModelHostEngine", "ByteIdTokenizer", "host_args", "is_model_host"]

MAX_SLOTS = 256


def is_model_host(cfg: dict) -> bool:
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return cfg.get("engine") == "model-host" or exe.startswith("saguaro-model")


def host_args(cfg: dict) -> list[str]:
    """The host's command line from a config."""
    args = [str(cfg["exe"]), "--serve", "--pack", str(cfg["pack"])]
    if cfg.get("family"):
        args += ["--family", str(cfg["family"])]
    devs = cfg.get("devices")
    if devs is not None:
        args += ["--devices", ",".join(str(d) for d in (devs if isinstance(devs, list) else [devs]))]
    numa = cfg.get("numa")             # the cards' NUMA nodes, one per device (absent: the host's probe)
    if numa is not None:
        args += ["--numa", ",".join(str(n) for n in (numa if isinstance(numa, list) else [numa]))]
    p2p = cfg.get("p2p")               # the P2P pairs [[0, 1], [2, 3]] ([] = none; absent: the host's probe)
    if p2p is not None:
        args += ["--p2p", ",".join(f"{int(a)}-{int(b)}" for a, b in p2p) or "none"]
    if cfg.get("layout"):              # the family's layout row, or "exec" (absent: the family's default)
        args += ["--layout", str(cfg["layout"])]
    for key, flag in (("parallel", "--parallel"), ("max_context", "--max-context"), ("draft", "--draft"),
                      ("chunk", "--chunk"), ("cells", "--cells"), ("session_dir", "--session-dir"),
                      ("resident", "--resident"), ("keep", "--keep")):
        if cfg.get(key) is not None:
            args += [flag, str(cfg[key])]
    return args


class ByteIdTokenizer:
    """One id per UTF-8 byte INSIDE a small vocabulary: the specials take the ids 248.. (bytes that never occur in
    UTF-8), so a 256-entry test vocabulary serves a chat.  The pack's own tokenizer replaces it for a real model."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    BASE = 248
    special_tokens = {s: 248 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": BASE + 1}

    def encode(self, text, parse_special=False, plain=()):
        if not parse_special:
            return list(text.encode("utf-8"))
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if text.startswith(s, i) and not any(a <= i < b for a, b in plain):
                    out.append(self.BASE + k)
                    i += len(s)
                    break
            else:
                j = i
                while j < len(text) and text[j] != "<":
                    j += 1
                j = max(j, i + 1)
                out.extend(text[i:j].encode("utf-8"))
                i = j
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            t = int(t)
            raw += self.SPECIALS[t - self.BASE].encode() if self.BASE <= t < self.BASE + len(self.SPECIALS) \
                else bytes([t & 0xFF])
        return raw.decode("utf-8", errors=errors)


def _sampling_kv(sampling: dict, stop_ids) -> dict:
    """The request's sampling as the bgen's kv (QE's sampling_keys names); no temperature = greedy."""
    kv = {}
    t = sampling.get("temperature")
    if isinstance(t, (int, float)) and float(t) > 0.0:
        kv["temperature"] = float(t)
        for k in ("top_p", "min_p"):
            v = sampling.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                kv[k] = float(v)
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            kv["top_k"] = tk if 1 <= tk <= 64 else 64
    pens = {"repetition_penalty": "penalty_repeat", "frequency_penalty": "penalty_freq",
            "presence_penalty": "penalty_present"}
    on = False
    for k, w in pens.items():
        v = sampling.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != (1.0 if k == "repetition_penalty" else 0.0):
            kv[w] = float(v)
            on = True
    if on:
        n = sampling.get("penalty_last_n")
        kv["penalty_last_n"] = n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 64
    seed = sampling.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        kv["seed"] = seed
    if stop_ids:
        kv["stop"] = ",".join(str(int(s)) for s in stop_ids)
    return kv


class ModelHostEngine:
    """One `saguaro-model` process, driven over wire 3."""

    QUIET_S = 0.5          # a heartbeat (None) when the slot has been quiet this long
    PLACE_S = 120.0        # the bplace answer's wait
    DRAIN_S = 60.0         # an early leave's drain to its bdone

    def __init__(self, cfg: dict, stop_ids=(), log_path=None, env=None):
        self.args = host_args(cfg)
        self.stop_ids = [int(s) for s in stop_ids]
        log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                     env=env, bufsize=0)
        self.client = EngineClient(self.proc, mode="frame")
        try:
            self.hello = self.client.handshake({})
        except Exception:
            self._kill()
            raise
        self.info: dict = {}
        self.max_context = 0
        from serve import wire
        while True:                                    # the load: info, then ready (or fatal)
            try:
                name, fields = wire.decode_frame(_read_frame(self.proc.stdout))
            except EOFError:
                code = self.proc.wait(timeout=30)
                self._kill()
                raise RuntimeError(f"the model host ended during its load (exit {code}); see its log") from None
            if name == "info":
                self.info.update(fields.get("entries") or {})
            elif name == "ready":
                self.max_context = int(fields.get("max_context") or 0)
                break
            elif name == "fatal":
                self._kill()
                raise RuntimeError(f"the model host refused to load: {fields.get('msg')}")
        self.multi = int(self.info.get("multi") or 1)
        self.family = self.info.get("family")
        self.control: queue.Queue = queue.Queue()
        self.slots = [queue.Queue() for _ in range(MAX_SLOTS)]
        self._placed: queue.Queue = queue.Queue()
        self._intake = threading.Lock()
        self._tls = threading.local()
        self.client.ended = False                      # (the client starts ended: the stream is open from here)
        self.client.open(lines=self.control, slot_queues=self.slots, on_message=self._on_message)
        self._errs = threading.Thread(target=self._control_loop, daemon=True)
        self._errs.start()

    # ---- the stream

    def _on_message(self, name, fields):
        if name == "bplace":
            self._placed.put(fields)
            return True
        slot = fields.get("slot")
        if isinstance(slot, int) and 0 <= slot < MAX_SLOTS:
            self.slots[slot].put((name, fields))
            return True
        if name == "badm":
            self._placed.put(fields)
            return True
        return False

    def _control_loop(self):
        while True:
            item = self.control.get()
            if item is None:
                return
            name, fields = item
            if name == "err":
                print(f"[saguaro] model host: {fields.get('msg')}", flush=True)

    # ---- the engine protocol

    @property
    def last(self) -> dict:
        return getattr(self._tls, "last", {})

    @last.setter
    def last(self, v: dict):
        self._tls.last = v

    @property
    def reused(self):
        return getattr(self._tls, "reused", None)

    @reused.setter
    def reused(self, v):
        self._tls.reused = v

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if embeddings is not None:
            raise ValueError("the model host serves no pictures yet")
        self.reused = None
        fields = {"max_new": int(max_new), "tokens": [int(t) for t in ids],
                  "sampling": _sampling_kv(sampling or {}, self.stop_ids)}
        if self.client.ended:
            raise RuntimeError(f"the model host is gone ({self.client.last_err or 'its pipe closed'})")
        with self._intake:
            self.client.send_message("bgen", fields)
            try:
                placed = self._placed.get(timeout=self.PLACE_S)
            except queue.Empty:
                raise RuntimeError("the model host did not place the request") from None
        if placed.get("ok") is False:
            raise RuntimeError(f"the model host refused the request ({placed.get('reason')})")
        slot = int(placed["slot"])
        q = self.slots[slot]
        done, err, stopped, produced = False, None, False, 0
        t0 = time.time()
        stats = {"prompt": len(ids), "mode": placed.get("mode")}
        try:
            while True:
                if cancel.is_set() and not stopped:
                    self.client.cancel_slot(slot)
                    stopped = True
                try:
                    item = q.get(timeout=self.QUIET_S)
                except queue.Empty:
                    if self.client.ended:
                        raise RuntimeError(f"the model host is gone ({self.client.last_err or 'its pipe closed'})")
                    if not stopped:
                        yield None                     # a heartbeat
                    continue
                if item is None:
                    raise RuntimeError(f"the model host is gone ({self.client.last_err or 'its pipe closed'})")
                name, f = item
                if name == "batch_token":
                    for t in f.get("tokens") or ():
                        produced += 1
                        if not stopped:
                            yield int(t)
                elif name == "bra":
                    self.reused = int(f.get("reused") or 0)
                    stats.update(reused=self.reused, prompt_ms=float(f.get("read_ms") or 0.0),
                                 wait_ms=float(f.get("wait_ms") or 0.0))
                elif name == "bre":
                    err = f.get("msg")
                elif name == "bdone":
                    done = True
                    self.last = dict(stats, generated=int(f.get("produced") or produced), finish=f.get("finish"),
                                     decode_ms=float(f.get("ms") or 0.0),
                                     drafts_accepted=f.get("drafts_accepted"), drafts_offered=f.get("drafts_offered"),
                                     total_ms=(time.time() - t0) * 1000)
                    if f.get("finish") == "error":
                        raise RuntimeError(f"the model host failed the request: {err or 'no reason given'}")
                    return
        finally:
            if not done:
                if not stopped:
                    try:
                        self.client.cancel_slot(slot)
                    except Exception:
                        pass
                end = time.monotonic() + self.DRAIN_S
                while time.monotonic() < end:
                    try:
                        item = q.get(timeout=0.5)
                    except queue.Empty:
                        if self.client.ended:
                            break
                        continue
                    if item is None or item[0] == "bdone":
                        break

    def close(self):
        try:
            self.client.send_message("quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            pass
        self._kill()

    def _kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass
