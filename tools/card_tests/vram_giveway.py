#!/usr/bin/env python3
"""tools/card_tests/vram_giveway.py - SAGUARO_VRAM_GIVEWAY on a card: a second process takes VRAM, the engine's
expert cache must give it way at once, answer meanwhile, and take it back once the VRAM is free again.

    ./tools/card_tests/vram_giveway.py CONFIG --port 8091 [--extra-mib 3072] [--hold-s 20] [--out scratch/vram_giveway]
    ./tools/card_tests/vram_giveway.py --hog MIB [--device N]        (the second process alone: takes MIB and holds it)

The run: a TEST COPY of the run config (cardrun: its own port, log and session folder) with SAGUARO_VRAM_GIVEWAY=1
and SAGUARO_VRAM_GIVEWAY_HOLD_S=--hold-s in its env; one warm-up answer; the card's GIVEWAY reading from /metrics
(engine.vram_giveway); then the hog - this script again in --hog mode, a separate process that hipMalloc's /
cudaMalloc's 256 MiB pieces (ctypes, no PyTorch) and touches each - for (free now - reserve) + --extra-mib, so the
cache has to give about --extra-mib.  While it holds: the cache must shrink within --give-s (10) and the hog must
get every piece (NVIDIA refuses a full card's allocation; AMD would move buffers to RAM, which the engine's own free
figure shows); one answer must come back.  Then the hog lets go: the cache must grow back to its full size within
--hold-s + --back-s (60).  The test protocol still holds: CLAIM line in /tmp/gpu-status, the box's own server
unloaded first, nothing of the standard install touched.

PASS (one line, with the evidence): the cache gave (state others_grew*, cache_mib below the full size) while the
hog held, the hog got all it asked for, the squeezed answer came back, the cache was full again after the hog left.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

PIECE_MIB = 256


# ---- pure: what the run decides (tools/card_tests/test_vram_giveway.py feeds these recorded samples)
def card_of(metrics: dict, dev: int = 0) -> dict | None:
    """The GIVEWAY reading of card `dev` from GET /metrics (engine.vram_giveway), None without one."""
    for c in ((metrics or {}).get("engine") or {}).get("vram_giveway") or []:
        if isinstance(c, dict) and int(c.get("dev", -1)) == dev:
            return c
    return None


def hog_mib(card: dict, extra_mib: int) -> int:
    """What the hog takes: the card's free VRAM past the reserve (free for the taking without any give) plus
    `extra_mib`, which only the cache can make room for; whole pieces."""
    room = max(0, int(card["free_mib"]) - int(card["reserve_mib"]))
    want = room + max(PIECE_MIB, int(extra_mib))
    return (want + PIECE_MIB - 1) // PIECE_MIB * PIECE_MIB


def judge(before: dict, squeezed: list, after: list, hog_got: int, hog_want: int, answered: bool) -> tuple:
    """(ok, line) from the reading before the hog, the readings while it held, and the readings after it left."""
    full = int(before["cache_full_mib"])
    if int(before["cache_mib"]) < full:
        return False, f"the cache was not at its full size before the hog ({before['cache_mib']} of {full} MiB)"
    gave = [c for c in squeezed if int(c["cache_mib"]) < full]
    if not gave:
        states = sorted({c["state"] for c in squeezed}) or ["no reading"]
        return False, f"the cache never gave while the hog held {hog_got} MiB (states: {', '.join(states)})"
    low = min(int(c["cache_mib"]) for c in gave)
    if hog_got < hog_want:
        return False, f"the hog got {hog_got} of {hog_want} MiB: the card stayed full (the cache gave down to {low} MiB)"
    if not answered:
        return False, f"no answer while squeezed (the cache gave down to {low} MiB)"
    back = [c for c in after if int(c["cache_mib"]) >= full]
    if not back:
        last = after[-1] if after else gave[-1]
        return False, (f"the cache did not take its VRAM back after the hog left: {last['cache_mib']} of {full} MiB, "
                       f"state {last['state']}")
    return True, (f"gave {full - low} MiB within the hog's hold ({gave[0]['state']}; others "
                  f"{max(int(c.get('others_mib', -1)) for c in gave)} MiB), answered squeezed, back to {full} MiB "
                  f"after the hog left ({back[0]['state']}, takes {back[0].get('takes')})")


# ---- the hog: a second process that holds VRAM
def _runtime():
    for lib, pre in (("libamdhip64.so", "hip"), ("libcudart.so", "cuda"), ("libcudart.so.13", "cuda"),
                     ("libcudart.so.12", "cuda")):
        try:
            return ctypes.CDLL(lib), pre
        except OSError:
            continue
    raise RuntimeError("neither libamdhip64.so nor libcudart.so loads: put the ROCm / CUDA runtime on LD_LIBRARY_PATH")


def hog(mib: int, device: int, hold_s: float) -> int:
    """Takes `mib` in 256 MiB pieces, touching each, retrying a refused piece for up to 20 s (the cache gives once a
    second); prints `HOG got=<MiB>` after each piece and `HOG holding` when done, then holds until stdin closes or
    `hold_s` passes."""
    rt, pre = _runtime()
    if getattr(rt, f"{pre}SetDevice")(ctypes.c_int(device)) != 0:
        print(f"HOG error=set_device_{device}", flush=True)
        return 1
    malloc, memset = getattr(rt, f"{pre}Malloc"), getattr(rt, f"{pre}Memset")
    sync = getattr(rt, f"{pre}DeviceSynchronize")
    got, ptrs = 0, []
    while got < mib:
        p = ctypes.c_void_p()
        t0 = time.monotonic()
        while malloc(ctypes.byref(p), ctypes.c_size_t(PIECE_MIB << 20)) != 0:
            if time.monotonic() - t0 > 20:
                print(f"HOG refused got={got}", flush=True)
                break
            time.sleep(0.5)
        else:
            memset(p, ctypes.c_int(1), ctypes.c_size_t(PIECE_MIB << 20))
            sync()
            ptrs.append(p)
            got += PIECE_MIB
            print(f"HOG got={got}", flush=True)
            continue
        break
    print(f"HOG holding got={got}", flush=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < hold_s:
        time.sleep(0.5)
        if sys.stdin.closed:
            break
    return 0


# ---- the run
def metrics(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
        return json.loads(r.read())


def watch(port: int, dev: int, seconds: float, until=None) -> list:
    out, t0 = [], time.monotonic()
    while time.monotonic() - t0 < seconds:
        c = card_of(metrics(port), dev)
        if c is not None and (not out or c != out[-1]):
            out.append(c)
            print(f"  t+{time.monotonic() - t0:5.1f}s {c['state']:<22} cache {c['cache_mib']:>6} of "
                  f"{c['cache_full_mib']} MiB, free {c['free_mib']} MiB, others {c['others_mib']} MiB", flush=True)
            if until is not None and until(c):
                break
        time.sleep(1.0)
    return out


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if "--hog" in argv:
        i = argv.index("--hog")
        dev = int(argv[argv.index("--device") + 1]) if "--device" in argv else 0
        return hog(int(argv[i + 1]), dev, float(os.environ.get("HOG_HOLD_S", "3600")))
    a = cardrun.parse_common("vram_giveway", argv, extra=[
        (("--extra-mib",), {"type": int, "default": 3072, "help": "VRAM only the cache can make room for (MiB)"}),
        (("--hold-s",), {"type": float, "default": 20.0, "help": "the give-way's take-back hold for this run"}),
        (("--give-s",), {"type": float, "default": 10.0, "help": "how soon the cache must give"}),
        (("--back-s",), {"type": float, "default": 60.0, "help": "slack past --hold-s for the take-back"}),
        (("--device",), {"type": int, "default": 0, "help": "the card's index as the engine counts it (dev=)"}),
    ], desc=__doc__)
    out = Path(a.out)
    tc_path, tc, exe = cardrun.write_test_config(Path(a.config), out, a.port)
    tc.setdefault("env", {}).update({"SAGUARO_VRAM_GIVEWAY": "1", "SAGUARO_VRAM_GIVEWAY_HOLD_S": str(a.hold_s)})
    tc_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    print(f"vram_giveway: engine {exe}, test config {tc_path}", flush=True)
    srv = cardrun.CardServer(tc_path, a.port, out)
    hog_proc = None
    try:
        srv.start()
        srv.wait_ready()
        cardrun.ask(a.port, {"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 32})
        before = watch(a.port, a.device, 15, until=lambda c: int(c["cache_mib"]) >= int(c["cache_full_mib"]))
        if not before:
            return cardrun.verdict(False, "no GIVEWAY reading in /metrics: is the engine new enough, and did it say "
                                          f"'SAGUARO_VRAM_GIVEWAY on'? ({srv.engine_log})")
        want = hog_mib(before[-1], a.extra_mib)
        env = dict(os.environ)
        for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if (tc.get("env") or {}).get(k):
                env[k] = tc["env"][k]
        # the engine's card: device 0 under the config's own visible-devices list, else its first "gpu" entry
        visible = any(env.get(k) for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))
        hog_dev = 0 if visible else int((tc.get("gpu") or [a.device])[0])
        print(f"vram_giveway: the hog takes {want} MiB on device {hog_dev}", flush=True)
        hog_proc = subprocess.Popen([sys.executable, __file__, "--hog", str(want), "--device", str(hog_dev)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        got, t0 = 0, time.monotonic()
        squeezed = []
        for line in hog_proc.stdout:
            if line.startswith("HOG got="):
                got = int(line.split("=")[1])
            if line.startswith("HOG holding") or line.startswith("HOG refused"):
                got = int(line.rsplit("=", 1)[1])
                break
        squeezed += watch(a.port, a.device, a.give_s)
        reply = cardrun.ask(a.port, {"messages": [{"role": "user", "content": "Count from one to ten in words."}],
                                     "max_tokens": 64})
        answered = cardrun.answer_of(reply)[1] is not None   # (a thinking answer's text may be all reasoning)
        squeezed += watch(a.port, a.device, 3)
        print(f"vram_giveway: the hog got {got} of {want} MiB in {time.monotonic() - t0:.0f} s; it lets go", flush=True)
        hog_proc.stdin.close()
        hog_proc.wait(timeout=60)
        hog_proc = None
        after = watch(a.port, a.device, a.hold_s + a.back_s,
                      until=lambda c: int(c["cache_mib"]) >= int(c["cache_full_mib"]))
        (out / "giveway-samples.json").write_text(json.dumps({"before": before, "squeezed": squeezed, "after": after,
                                                              "hog_mib": want, "hog_got": got}, indent=1))
        ok, line = judge(before[-1], squeezed, after, got, want, answered)
        return cardrun.verdict(ok, line + f" (samples: {out / 'giveway-samples.json'}, engine log {srv.engine_log})")
    finally:
        if hog_proc is not None:
            hog_proc.kill()
        srv.stop()


if __name__ == "__main__":
    sys.exit(main())
