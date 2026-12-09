#!/usr/bin/env bash
# scratch/evict-skip-other/run.sh - the evict-skip-saved card proof for the manager (PLAN-evict-skip-other:
# QFN's evict-skip-saved at every other engine's seam - this worktree has no GPU and ran none, so the engines
# were built and their CPU tests run, never served).
#
# What it proves (the plan's line: "never a synchronous whole-file write on the serving loop for an unchanged
# conversation" - QFN's already_saved, identity + length, at each changed engine's own seam):
#   glm  src/program/generate.cpp's slot_put: the same long prompt sent three times, with
#        SAGUARO_GLM_SLOT_ROUNDTRIP=1 (the engine's own test hook: on every restore the conversation is put and
#        taken back through the slot table).  Request 2's set-aside writes the first slot file; request 3's
#        put - snap_in_slot forced false, the slot list holding exactly those 2047 tokens - finds it and keeps
#        it: the log carries "a 2047-token conversation is already saved at its length: no write" and the slot
#        file stands untouched.  Without the check the supersede loop drops the equal slot and rewrites it.
#   ik2  src/ik2/ik2_main.cu's park_active (+ ik2_convs.hpp's trim_parked/save_all): conversation A (a long
#        prompt plus the engine's own answer, read back from its T lines) is parked and - SAGUARO_IK2_KEEP=1,
#        the next switch making the table trim - written to the folder; the whole conversation is then sent back
#        with max_new=0 (read, nothing generated: the conversation stands exactly as it was, its whole history
#        back in the cache); the next switch parks it again: the log carries "a conversation of N tokens is
#        already saved at its length: no write" and conv-<fnv1a(A)>.ik2c - the driver computes the name - is
#        untouched.  Without the check the park re-captures the snapshot and the trim rewrites the same file.
#   ling src/ling/ling_main.cu's push_snap: 26 distinct prompts push 52 points into the rolling RAM cache
#        (count-capped at max_snaps <= 24, the budget measured from the host's free RAM), so the first prompt's
#        point is evicted from the cache while its file stands in the restore folder; sending that prompt again
#        reaches the folder's own check (the read path joins RAM points only, so the prompt re-reads from 0):
#        the log carries "a point of 100 tokens is already saved at its length: no write" and every file the
#        cache phase wrote is untouched.  The exit save then writes the answers' points - new files, expected,
#        and skipped where the folder already holds them (its own check, predating this change).
#
# usage: run.sh glm|ik2|ling EXE [ENGINE_ARGS...]   (TOKEN=<id> overrides the prompt's token, default 1)
#   ENGINE_ARGS  the engine's own model args, as its card config's "args" (e.g. --model path --max-context 32768,
#                or --pack path); --serve is added by the driver, and for ling --restore-dir points at the
#                script's own fresh folder under out/.  Pass no slot/restore env or flags of your own: the run
#                sets them (below), and a model split over several GPUs turns GLM's slots off (model.fast()
#                false) and the check reports inapplicable rather than failing.
# The scenario folders are fresh per run under out/ (the pack's and the model's own are never touched); the
# engine's stderr goes to out/<engine>.log, its selected stdout lines to this script's stdout.
#
# The verdict (printed by the driver): every request answered (a DONE each), the skip line present, and nothing
# already on disk rewritten (size + mtime identical; for glm and ik2 no file may appear or go, for ling the
# exit save's new files are expected).  Exit 0 when the skip fired and the folder stands; 1 when a request went
# unanswered, the skip did not fire, or a file changed; 2 setup; 3 the feature is off on this host (GLM's slots
# need a single-GPU model and no SAGUARO_GLM_NO_REUSE; IK2's keeping needs SAGUARO_IK2_KEEP>0 and no
# KV-streaming/Q4; Ling's restore points need the measured RAM headroom) and the check is inapplicable.
# Beforehand: a CLAIM in /tmp/gpu-status, the production service stopped (start it again after).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=${1:?usage: run.sh glm|ik2|ling EXE [ENGINE_ARGS...]}
EXE=${2:?usage: run.sh glm|ik2|ling EXE [ENGINE_ARGS...]}
shift 2
OUT=$HERE/out
mkdir -p "$OUT"
EXE=$(readlink -f "$EXE")
[ -x "$EXE" ] || { echo "no engine at $EXE"; exit 2; }
TOKEN=${TOKEN:-1}

# the driver (written once beside this script): the serve loop's own stdin/stdout protocol, no server, no ports
cat > "$HERE/drive.py" <<'PYEOF'
#!/usr/bin/env python3
"""scratch/evict-skip-other/drive.py - one engine run for run.sh: the serve loop's own stdin/stdout protocol.

The evict-skip-saved proof at each changed engine's seam (run.sh's header names the three and why each scenario
fires its skip).  Requests go one at a time, each waited for its DONE; the engine is ended with QUIT.  Its
stderr goes to --log (the verdict's greps read it there), selected lines to stdout.  Exit: 0 the skip fired and
nothing already on disk was rewritten; 1 a request went unanswered, the skip did not fire, or a file changed;
2 setup; 3 the feature is off on this host and the check is inapplicable."""
import argparse, os, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True, choices=["glm", "ik2", "ling"])
ap.add_argument("--exe", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--slots", required=True)   # the scenario's slot/restore folder (run.sh made it fresh)
ap.add_argument("--token", type=int, default=1)
ap.add_argument("--prompt", type=int, default=2048)
ap.add_argument("--points", type=int, default=26)
ap.add_argument("extra", nargs="*", default=[])   # after the flags: the engine's own args (run.sh's ENGINE_ARGS)
a = ap.parse_args()

done_ev = threading.Event()
lines = []
lock = threading.Lock()

def reader(p):
    for line in p.stdout:
        line = line.rstrip("\n")
        with lock:
            lines.append(line)
            if line.startswith("DONE"):
                done_ev.set()
            if line.startswith(("READY", "ERR", "INFO")) or "already saved" in line or "no write" in line \
                    or "saved a" in line or "set aside" in line or "back in the cache" in line \
                    or "was dropped" in line or "not set aside" in line:
                print(line, flush=True)

def wait_ready(p, t0, limit=3600):
    while time.time() - t0 < limit:
        with lock:
            if any(l.startswith("READY") for l in lines):
                return True
        if p.poll() is not None:
            print("the engine ended before READY", flush=True)
            return False
        time.sleep(1)
    print("no READY within the hour", flush=True)
    return False

def req(p, ids, maxnew, limit, what):
    """One GEN line, waited for its DONE; returns the tokens its T lines produced (None: never answered)."""
    done_ev.clear()
    with lock:
        start = len(lines)
    p.stdin.write(f"GEN {maxnew} {','.join(str(int(t)) for t in ids)}\n")
    p.stdin.flush()
    t0 = time.time()
    while time.time() - t0 < limit:
        if done_ev.is_set():
            done_ev.clear()
            time.sleep(0.3)   # the last T lines land with the DONE
            with lock:
                mine = lines[start:]
            toks = []
            for l in mine:
                if l.startswith("T "):
                    f = l.split()
                    if len(f) >= 2:
                        try:
                            toks.append(int(f[-1]))
                        except ValueError:
                            pass
            return toks
        if p.poll() is not None:
            print(f"{what}: the engine ended", flush=True)
            return None
        time.sleep(0.5)
    print(f"{what}: no DONE within {limit}s", flush=True)
    return None

def stop(p):
    try:
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        p.kill()

def snap_dir(d):
    out = {}
    try:
        for name in os.listdir(d):
            fp = os.path.join(d, name)
            if os.path.isfile(fp):
                st = os.stat(fp)
                out[name] = (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        pass
    return out

def wait_files(d, n, limit_s):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        cur = snap_dir(d)
        if len([k for k in cur if not k.endswith(".tmp")]) >= n:
            return cur
        time.sleep(1)
    return snap_dir(d)

def quiesce(d, stable_s=5.0, limit_s=300):
    """Wait until the folder's listing stops changing (a background write's rename landed)."""
    t0, last, change = time.time(), snap_dir(d), time.time()
    while time.time() - t0 < limit_s:
        time.sleep(1)
        cur = snap_dir(d)
        if cur != last:
            last, change = cur, time.time()
        elif time.time() - change >= stable_s:
            return cur
    return last

def count_pat(path, pats):
    n, hits = 0, []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if any(s in line for s in pats):
                    n += 1
                    hits.append(line.rstrip())
    except OSError:
        pass
    return n, hits

def fnv1a_64(vals):
    h = 1469598103934665603
    for x in vals:
        h = ((h ^ (x & 0xFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h

SKIP = ["already saved at its length: no write"]

def main():
    os.makedirs(a.slots, exist_ok=True)
    with open(a.log, "w") as log:
        p = subprocess.Popen([a.exe] + a.extra + ["--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=log, text=True, bufsize=1)
        th = threading.Thread(target=reader, args=(p,), daemon=True)
        th.start()
        if not wait_ready(p, time.time()):
            stop(p)
            return 2
        t_start = time.time()

        if a.engine == "glm":
            P = [a.token] * a.prompt
            if req(p, P, 8, 1800, "request 1 (the prompt, read from 0)") is None:
                stop(p); return 1
            if req(p, P, 8, 1800, "request 2 (the same prompt: its set-aside writes the first slot)") is None:
                stop(p); return 1
            base = wait_files(a.slots, 1, 120)
            if not base:
                print("VERDICT: no slot file appeared - GLM's slots are off on this host (the model is not fast: "
                      "a multi-GPU split, or SAGUARO_GLM_NO_REUSE; the log's glm slots lines say which); the "
                      "check is inapplicable", flush=True)
                stop(p); return 3
            base = quiesce(a.slots, 5.0, 120)
            if req(p, P, 8, 1800, "request 3 (the same prompt again: the set-aside must find the slot)") is None:
                stop(p); return 1
            stop(p)
            end = snap_dir(a.slots)
            changed = sorted(k for k in base if k in end and end[k] != base[k])
            new = sorted(k for k in end if k not in base)
            gone = sorted(k for k in base if k not in end)
            skips, hits = count_pat(a.log, SKIP)
            print(f"driver: requests answered 3/3 in {time.time()-t_start:.0f}s; slot files at baseline "
                  f"{len(base)}, at end {len(end)}", flush=True)
            print(f"driver: skip lines: {skips}", flush=True)
            for h in hits[:4]:
                print(f"   {h}", flush=True)
            print(f"driver: changed {changed or 'none'}; new {new or 'none'}; gone {gone or 'none'}", flush=True)
            ok = skips >= 1 and not changed and not new and not gone
            print("VERDICT:", "the skip fired and the slot file stands untouched - the equal slot is kept, "
                  "not superseded and rewritten" if ok else
                  "the check failed: the skip line is missing or a slot file changed / appeared / went - the "
                  "lines and listings above say which", flush=True)
            return 0 if ok else 1

        if a.engine == "ik2":
            P = [a.token] * a.prompt
            Q = [a.token + 1] * 64
            W = [a.token + 2] * 64
            Q2 = [a.token + 3] * 64
            r1 = req(p, P, 8, 1800, "request 1 (the conversation)")
            if r1 is None:
                stop(p); return 1
            A = P + r1   # the conversation as the engine left it: the prompt plus its own answer
            if req(p, Q, 8, 600, "request 2 (the switch that parks the conversation)") is None:
                stop(p); return 1
            if req(p, W, 8, 600, "request 3 (the switch the table trims: the conversation goes to the folder)") is None:
                stop(p); return 1
            base = wait_files(a.slots, 1, 300)
            if not base:
                print("VERDICT: no conversation file appeared - IK2's keeping is off on this host (the log: "
                      "SAGUARO_IK2_KEEP, KV-streaming or KV-Q4 turn it off); the check is inapplicable",
                      flush=True)
                stop(p); return 3
            base = quiesce(a.slots, 5.0, 120)
            fn = "conv-%016x.ik2c" % fnv1a_64(A)
            if req(p, A, 0, 600, "request 4 (the whole conversation back, nothing generated)") is None:
                stop(p); return 1
            if req(p, Q2, 8, 600, "request 5 (the switch that parks it again: it must be found saved)") is None:
                stop(p); return 1
            stop(p)
            end = snap_dir(a.slots)
            changed = sorted(k for k in base if k in end and end[k] != base[k])
            new = sorted(k for k in end if k not in base)
            gone = sorted(k for k in base if k not in end)
            skips, hits = count_pat(a.log, SKIP)
            print(f"driver: requests answered 5/5 in {time.time()-t_start:.0f}s; the conversation is {len(A)} "
                  f"tokens; its file {fn}: at baseline {fn in base}, at end {fn in end}", flush=True)
            print(f"driver: skip lines: {skips}", flush=True)
            for h in hits[:4]:
                print(f"   {h}", flush=True)
            print(f"driver: changed {changed or 'none'}; new {new or 'none'}; gone {gone or 'none'}", flush=True)
            ok = skips >= 1 and not changed and not new and not gone
            print("VERDICT:", "the skip fired and the conversation's file stands untouched - it was neither "
                  "re-captured nor rewritten" if ok else
                  "the check failed: the skip line is missing or a file changed / appeared / went - the lines "
                  "and listings above say which", flush=True)
            return 0 if ok else 1

        # ling: the restore folder's own check, on the main path (push_snap)
        prompts = [[1000 + i] * 100 for i in range(a.points)]
        answered = 0
        for i, pr in enumerate(prompts):
            if req(p, pr, 8, 600, f"phase 1 request {i} (a distinct prompt)") is None:
                stop(p); return 1
            answered += 1
        base = wait_files(a.slots, a.points, 600)
        if not base:
            print("VERDICT: no point file appeared - Ling's restore points are off on this host (the measured "
                  "RAM headroom keeps no snapshot: max_snaps 0; the log's ling restore lines say which); the "
                  "check is inapplicable", flush=True)
            stop(p); return 3
        base = quiesce(a.slots, 5.0, 120)
        if len(base) < a.points:
            print(f"driver: warning: {len(base)} of {a.points} point files at the baseline (the writer lagged?)",
                  flush=True)
        if req(p, prompts[0], 8, 600, "phase 2 (the evicted point's prompt again: the folder must be consulted)") is None:
            stop(p); return 1
        answered += 1
        stop(p)   # the exit save writes the answers' points: new files, and skipped where the folder holds them
        end = snap_dir(a.slots)
        changed = sorted(k for k in base if k in end and end[k] != base[k])
        new = sorted(k for k in end if k not in base)
        gone = sorted(k for k in base if k not in end)
        skips, hits = count_pat(a.log, SKIP)
        print(f"driver: requests answered {answered}/{a.points + 1} in {time.time()-t_start:.0f}s; point files "
              f"at baseline {len(base)}, new at end {len(new)} (the exit save's - the answers' points)", flush=True)
        print(f"driver: skip lines: {skips}", flush=True)
        for h in hits[:4]:
            print(f"   {h}", flush=True)
        print(f"driver: baseline files changed {changed or 'none'}; gone {gone or 'none'}", flush=True)
        ok = skips >= 1 and not changed and not gone
        print("VERDICT:", "the skip fired and every file the cache phase wrote stands untouched - the point "
              "the folder holds exactly is not written again" if ok else
              "the check failed: the skip line is missing or a baseline file changed / went - the lines and "
              "listings above say which", flush=True)
        return 0 if ok else 1

sys.exit(main())
PYEOF

case "$ENGINE" in
  glm)
    D=$OUT/glm-slots; rm -rf "$D"; mkdir -p "$D"
    echo "== glm: the same long prompt three times, SAGUARO_GLM_SLOT_ROUNDTRIP=1 (slot dir $D)"
    env SAGUARO_GLM_SLOTS=2 SAGUARO_GLM_SLOT_MIN=64 SAGUARO_GLM_SLOT_DIR="$D" \
        SAGUARO_GLM_CKPTS=0 SAGUARO_GLM_SLOT_ROUNDTRIP=1 \
      python3 "$HERE/drive.py" --engine glm --exe "$EXE" --log "$OUT/glm.log" --slots "$D" \
        --token "$TOKEN" --prompt 2048 -- "$@"
    ;;
  ik2)
    D=$OUT/ik2-slots; rm -rf "$D"; mkdir -p "$D"
    echo "== ik2: a conversation parked, trimmed to the folder, sent back whole at max_new=0, parked again"
    echo "   (SAGUARO_IK2_KEEP=1, slot dir $D)"
    env SAGUARO_IK2_SLOT_DIR="$D" SAGUARO_IK2_KEEP=1 \
      python3 "$HERE/drive.py" --engine ik2 --exe "$EXE" --log "$OUT/ik2.log" --slots "$D" \
        --token "$TOKEN" --prompt 2048 -- "$@"
    ;;
  ling)
    D=$OUT/ling-rp; rm -rf "$D"; mkdir -p "$D"
    echo "== ling: 26 distinct prompts evict the first point from the RAM cache; it is sent again"
    echo "   (restore dir $D, SAGUARO_LING_RESTORE_BG=1)"
    env SAGUARO_LING_RESTORE_BG=1 \
      python3 "$HERE/drive.py" --engine ling --exe "$EXE" --log "$OUT/ling.log" --slots "$D" \
        --token "$TOKEN" --points 26 -- "$@" --restore-dir "$D"
    ;;
  *)
    echo "unknown engine $ENGINE (glm|ik2|ling)"; exit 2;;
esac
RC=$?
echo
if [ $RC -eq 0 ]; then
  echo "run.sh: PASS - the skip fired and nothing already on disk was rewritten (the log: $OUT/<engine>.log)"
elif [ $RC -eq 3 ]; then
  echo "run.sh: INAPPLICABLE - the feature is off on this host; the manager's read of the lines above decides"
else
  echo "run.sh: FAIL (rc=$RC) - the lines above and the log say which request or file"
fi
exit $RC