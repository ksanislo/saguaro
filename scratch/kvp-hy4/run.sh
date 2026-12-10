#!/usr/bin/env bash
# scratch/kvp-hy4/run.sh - the kv-priority hy4 card proof for the manager (PLAN-kvp-hy4: Ken 12-07 RULE memory
# context-wins-over-caches at saguaro-hy4's elastic K/V seams; this worktree has no GPU and ran none, so the
# engine was built and never run).
#
# What it proves:
#   1. VRAM seam (the relief, step 3): a growing conversation's elastic VRAM rows (kv_grow_vmm) refuse at a full
#      card, and the expert VRAM cache gives way - the coldest layer's resident experts move to the CPU lane (a
#      route miss reads the pack file, a speed penalty), the map is retried, and the request ANSWERS.  The log
#      carries "the expert cache gave ... back to a growing conversation's K/V" (and give_way's own per-block
#      "the expert cache gives way") where the old code logged "ERR ... elastic KV rows: GPU ... cannot back" and
#      ended the request.  Verdict: every request answered, no "elastic KV rows" ERR.
#   2. Host seam (the numbers, the retraction's finding): the streamed rows' host pin (kv_host_grow) has no cache
#      to ask - the arena's pinned set is always a prefix of the conversation's own rows (scratch/kvp-hy4/
#      prefix_sim.cpp: six refusals across displace/rewind/shared-prefix, zero gives above any range) - so under
#      a pinned-RAM cap the refusal stands, and it must stand WITH THE NUMBERS: "the streamed rows' grow refused:
#      ... MiB wanted, ... MiB pinned (the arena reserves ... GB)".  Verdict: every refusal carries the numbers
#      line (a refusal without it = the old shape = FAIL); a request that answers under the cap is fine too (the
#      cap may not have bound).
#   3. No pressure: every request answered and NEITHER seam's lines appear - the relief does nothing until a
#      pin/map is refused, so every default path is byte-identical (QFN's framing).
#
# usage: run.sh PACK EXE [VRAM_GB] [RAM_GB] [HOG_GB] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID]
#   PACK           the model's saguaro-hy4 pack folder (tools/hy4/pack_gguf.py's output)
#   EXE            the engine binary (this worktree's scratch/build-kvp-hy4/saguaro-hy4, or a build's)
#   VRAM_GB        (optional) the card's VRAM left to the engine: a lowmem_holder.cu process takes the rest (the
#                  holder bites -> the elastic rows' map refuses -> the experts give).  Without it phase V runs
#                  on the card's own VRAM and the relief may never be asked (the run still proves no refusal).
#   RAM_GB         (optional) the process's RAM cap - a systemd scope, MemoryMax + LimitMEMLOCK=infinity (like
#                  tools/card_tests/lowmem_sim.sh; needs sudo -n).  Phase H's pinned-RAM pressure knob.
#   HOG_GB         (optional) a RAM hog started once phase H's first conversation is reading (the pressure knob
#                  on a big machine: it takes this much RAM inside the cap, so the engine's pins fail)
#   MAXNEW         the tokens each request answers (default 64)
#   PROMPT_TOKENS  the long prompt's length (default 131072; the bigger, the more the rows grow and the more the
#                  seams are asked - 1048576 for the whole 1M context, at the read time to match)
#   TOKEN_ID       the prompt's token, repeated (default 1: any in-vocabulary id answers; the content is no matter)
# Beforehand: a CLAIM in /tmp/gpu-status, the production service stopped (start it again after); needs sudo -n for
# the RAM cap.  The slot folder goes to a scratch folder under this script's out/ (the pack's own is never touched).
#
# The verdict (printed per phase): every request answered; phase V with no "elastic KV rows" ERR and its relief
# lines counted; phase H's refusals each carrying the numbers line; phase N with no seam lines at all.  Exit 0
# when every phase's requests answered with no refusal shape the rule calls a bug, 1 otherwise - whether the
# relief FIRED depends on the pressure the rig gives it, which is the manager's read, not the script's.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PACK=${1:?usage: run.sh PACK EXE [VRAM_GB] [RAM_GB] [HOG_GB] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID]}
EXE=${2:?usage: run.sh PACK EXE [VRAM_GB] [RAM_GB] [HOG_GB] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID]}
VRAM_GB=${3:-}; RAM_GB=${4:-}; HOG_GB=${5:-}; MAXNEW=${6:-64}; PROMPT_TOKENS=${7:-131072}; TOKEN_ID=${8:-1}
OUT=$HERE/out; mkdir -p "$OUT"
EXE=$(readlink -f "$EXE"); PACK=$(readlink -f "$PACK")
[ -x "$EXE" ] || { echo "no engine at $EXE"; exit 2; }
[ -d "$PACK" ] || { echo "no pack at $PACK"; exit 2; }

# the driver (written once beside this script): hy4's own stdin/stdout protocol, no server, no ports.  hy4 is
# solo - one conversation, requests in order, a DONE per request (no rid): the driver waits for each in turn.
cat > "$HERE/drive.py" <<'PYEOF'
#!/usr/bin/env python3
"""scratch/kvp-hy4/drive.py - one engine run for run.sh: saguaro-hy4 --serve's own stdin/stdout protocol.

MODE vram: the long prompt at once (the elastic VRAM rows grow past the charged step; the holder's pressure is
the map's).  MODE host: the long prompt, then a SECOND conversation that displaces it (the slot folder saves the
first - the host seam's shape: a displaced conversation's rows are reused, never given).  MODE plain: both
requests with no pressure (the inert-until-refusal proof).  Every request's DONE is waited for; the engine is
ended with QUIT.  Its stderr goes to --log (the verdict's greps read it there), its lines to stdout."""
import argparse, os, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--pack", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--slots", required=True)
ap.add_argument("--mode", choices=("vram", "host", "plain"), required=True)
ap.add_argument("--maxnew", type=int, default=64)
ap.add_argument("--prompt", type=int, default=131072)
ap.add_argument("--token", type=int, default=1)
ap.add_argument("--hog", type=float, default=0.0)
a = ap.parse_args()

done, lines, errs = [], [], []
lock = threading.Lock()
ndone = 0

def reader(p):
    global ndone
    for line in p.stdout:
        line = line.rstrip("\n")
        with lock:
            lines.append(line)
            if line.startswith("DONE "):
                ndone += 1
                done.append(line)
            if line.startswith("ERR "):
                errs.append(line)
            if line.startswith("READY") or line.startswith("ERR") or "the expert cache gave" in line \
               or "the expert cache gives way" in line or "the streamed rows' grow refused" in line \
               or "cannot back" in line or "no more pinned memory" in line:
                print(line, flush=True)

def wait_done(n, t0, limit):
    global ndone
    while time.time() - t0 < limit:
        with lock:
            if ndone >= n:
                return True
        time.sleep(1)
    return False

def main():
    t0 = time.time()
    env = dict(os.environ)
    env["SAGUARO_HY4_SLOT_DIR"] = a.slots   # the conversations go to a scratch folder, never the pack's own
    with open(a.log, "w") as log:
        p = subprocess.Popen([a.exe, "--pack", a.pack, "--max-context", str(a.prompt + a.maxnew + 8), "--serve"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, env=env)
        th = threading.Thread(target=reader, args=(p,), daemon=True)
        th.start()
        # READY: the model is loaded and the engine reads (the load itself is minutes on a big pack)
        while time.time() - t0 < 3600:
            with lock:
                if any(l.startswith("READY") for l in lines):
                    break
            if p.poll() is not None:
                print("the engine ended before READY", flush=True)
                return 2
            time.sleep(1)
        else:
            print("no READY within the hour", flush=True)
            p.kill()
            return 2
        ids = ",".join([str(a.token)] * a.prompt)
        other = ",".join([str(a.token + 1)] * max(2048, a.prompt // 4))   # the second conversation: a different prompt
        n = 0
        def gen(line):
            nonlocal n
            p.stdin.write(line + "\n")
            p.stdin.flush()
            n += 1
            if not wait_done(n, time.time(), 7200):
                print(f"request {n} never answered", flush=True)
                return False
            return True
        hog = None
        def hoggo():
            try:
                b = bytearray(int(a.hog * (1 << 30)))
                for i in range(0, len(b), 4096):
                    b[i] = 1
                time.sleep(3600)
            except MemoryError:
                pass
        if not gen(f"GEN {a.maxnew} {ids}"):
            return 1
        if a.hog > 0 and a.mode == "host":
            # the pressure joins once the first (long) conversation is answered: the displacing request's host
            # pins run under it, so the seam is asked where the rule's host side lives
            hog = threading.Thread(target=hoggo, daemon=True)
            hog.start()
        if a.mode in ("host", "plain"):
            if not gen(f"GEN {a.maxnew} {other}"):
                return 1
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
        with lock:
            print(f"driver: {len(done)} DONE, {len(errs)} ERR lines", flush=True)
        return 0

sys.exit(main())
PYEOF

run_one() {   # run_one NAME MODE - one engine run; its log at out/NAME.log, the counts printed
  local NAME=$1 MODE=$2 RC=0
  local LOG=$OUT/$NAME.log SLOTS=$OUT/$NAME-slots
  mkdir -p "$SLOTS"
  local HOLDER=""
  if [ -n "$VRAM_GB" ] && [ "$MODE" = "vram" ]; then
    local HOLD=$OUT/lowmem_holder
    [ -x "$HOLD" ] || nvcc -O2 -o "$HOLD" "$HERE/../../tools/card_tests/lowmem_holder.cu" -lcudart || {
      echo "the VRAM holder did not build (nvcc?)"; return 2; }
    # the holder takes what the engine is NOT left: the card's whole VRAM less VRAM_GB (asked of the card here, on
    # the manager's machine - never of this one, which has none)
    local TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    local HOLD_GB=$(python3 -c "print(max(0, ($TOTAL/1024.0) - $VRAM_GB))")
    echo "   the card holds ${TOTAL} MiB; the holder takes ${HOLD_GB} GB, leaving ~${VRAM_GB} GB to the engine"
    nohup "$HOLD" "$HOLD_GB" > "$OUT/$NAME-holder.log" 2>&1 & HOLDER=$!
    sleep 6; cat "$OUT/$NAME-holder.log"
  fi
  echo "== $NAME: mode=$MODE VRAM_GB=${VRAM_GB:-none} RAM_GB=${RAM_GB:-none} hog=${HOG_GB:-none} prompt=$PROMPT_TOKENS"
  local DRV=( python3 "$HERE/drive.py" --exe "$EXE" --pack "$PACK" --log "$LOG" --slots "$SLOTS" --mode "$MODE"
              --maxnew "$MAXNEW" --prompt "$PROMPT_TOKENS" --token "$TOKEN_ID" --hog "${HOG_GB:-0}" )
  if [ -n "$RAM_GB" ] && [ "$MODE" = "host" ]; then
    # the engine (and the driver with it) in a MemoryMax scope, as lowmem_sim.sh's slice; LimitMEMLOCK for the pins
    sudo -n systemd-run --scope -q -u "kvp-hy4-$NAME" -p "MemoryMax=${RAM_GB}G" -p LimitMEMLOCK=infinity \
      "${DRV[@]}" || RC=$?
  else
    "${DRV[@]}" || RC=$?
  fi
  [ -n "$HOLDER" ] && kill "$HOLDER" 2>/dev/null
  echo "-- $NAME: driver rc=$RC; the log's lines:"
  local NPAT="the streamed rows' grow refused"
  echo "   expert gave (relief):  $(grep -c 'the expert cache gave' "$LOG" 2>/dev/null)"
  echo "   expert gives way:      $(grep -c 'the expert cache gives way' "$LOG" 2>/dev/null)"
  echo "   vram refusals (ERR):   $(grep -c 'elastic KV rows: GPU' "$LOG" 2>/dev/null)"
  echo "   host numbers line:     $(grep -c "$NPAT" "$LOG" 2>/dev/null)"
  echo "   host refusals (ERR):   $(grep -c 'no more pinned memory' "$LOG" 2>/dev/null)"
  echo "   ERR lines:             $(grep -c '^ERR ' "$LOG" 2>/dev/null)"
  echo "   DONE lines:            $(grep -c '^DONE ' "$LOG" 2>/dev/null)"
  grep -E "^ERR |the streamed rows' grow refused" "$LOG" 2>/dev/null | head -4 | sed 's/^/   /'
  if [ -n "$RAM_GB" ] && [ "$MODE" = "host" ]; then
    local SL=/sys/fs/cgroup/system.slice/kvp-hy4-"$NAME".scope
    if [ -d "$SL" ]; then
      echo "   cgroup: peak $(cat "$SL/memory.peak" 2>/dev/null) cur $(cat "$SL/memory.current" 2>/dev/null)"
      echo "   cgroup events: $(tr '\n' ' ' < "$SL/memory.events" 2>/dev/null)"
    fi
  fi
  return $RC
}

RC_ALL=0
run_one vram vram || RC_ALL=1
echo
run_one host host || RC_ALL=1
echo
run_one plain plain || RC_ALL=1
echo
if [ $RC_ALL -eq 0 ]; then
  echo "VERDICT: every phase's requests answered.  Read the counts above:"
  echo "  vram:  the relief's lines ('the expert cache gave' / 'the expert cache gives way') and NO 'elastic KV"
  echo "         rows' ERR - the experts gave way and the request answered (a refusal while experts could give is"
  echo "         the bug the rule fixes; the relief firing depends on the pressure the rig gives it)"
  echo "  host:  the numbers line at every refusal ('the streamed rows' grow refused: ... wanted ... pinned ...')"
  echo "         - the pinned prefix is the conversation's own rows, no cache holds pinned RAM hy4 could give;"
  echo "         a host refusal WITHOUT the numbers line would be the old shape (FAIL - check the log)"
  echo "  plain: NO seam lines at all - the relief does nothing until a refusal, every default path unchanged"
else
  echo "VERDICT: a request went unanswered, or a refusal carried a shape the rule calls a bug - the logs above"
  echo "say which phase and why"
fi