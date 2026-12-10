#!/usr/bin/env bash
# scratch/kvp-mm3/run.sh - the kv-priority MiniMax-M3.1 card proof for the manager (src/mm3).
# Ken 12-07 RULE memory: context-wins-over-caches - a growing conversation's K/V takes from the idle
# conversations' pinned host K/V before a request is refused.  This worktree has no GPU and ran none, so the
# engine was compiled per-file (nvcc mm3_model.cu, g++ mm3_main.cpp + the symbol check), never run; this script
# is for the manager's cards.
#
# What it proves:
#   The relief - the walk mm3::set_kv_relief registers in serve_multi (mm3_main.cpp), the give-back
#   Model::kvh_release_conv (mm3_model.cu, which syncs the cards quiet then unregisters each run at its base and
#   madvise's MADV_DONTNEED), at the pin seam kvh_ensure - fires under host-RAM pressure: a conversation whose
#   elastic host K/V grow cannot pin (the driver's cudaHostRegister / the mmap refuses inside the RAM cap) asks
#   the idle conversations' pinned host K/V (least recently used first, never the growing one's own, nor a busy
#   conversation's), gives it back to the OS, clears the victim's serve-side cache, retries the whole grow once
#   and lands it.  The log carries "saguaro mm3: KV streaming: conversation S gave X MB of pinned host K / V back
#   to conversation G's grow (...)" where the old code refused with "conversation G needs X MB more pinned host
#   K / V (...); the caches gave 0 MB (RAM?)" (ERR, the request ends) - the bug the rule fixes.
#
#   TWO ARMS, because the relief carries NO switch of its own - it rides SAGUARO_MM3_KV_HOST_ELASTIC (on by
#   default) and is inert until a pin is refused, the QFN / GLM kv-priority shape, not DS4's SAGUARO_DS4_KV_PRIORITY:
#     pressured - a RAM cap (RAM_GB, a systemd MemoryMax scope) and the RAM hog (HOG_GB, joined inside the cap
#                 once the victims are set) make a pin refuse, so the relief must fire: give-back lines appear and
#                 every request is answered with no refusal.
#     free      - no cap, no hog: the grow simply pins, the relief stays inert (no give-back line), every request
#                 is answered.  This is the byte-identical-when-RAM-is-not-the-constraint half.  The verdict's
#                 contrast (pressured give-backs > free give-backs, ideally > 0 vs 0) is the proof.
#
#   The answers are the model's own either way: a conversation that gives its host K/V back reads from token 0 -
#   or its saved file, with SAGUARO_MM3_SLOT_DIR set - when it returns, a speed penalty, not a wrong answer.
#
# usage: run.sh PACK EXE [RAM_GB] [VRAM_GB] [LANES] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID] [HOG_GB] [CTX]
#   PACK           the model's maya-mm3 pack folder (the engine's --pack value; usage's <model>/maya-mm3)
#   EXE            the engine binary (build/maya-mm3, or this worktree's scratch build)
#   RAM_GB         (optional) the engine process's RAM cap - a systemd scope, MemoryMax (like
#                  tools/card_tests/lowmem_sim.sh; needs sudo -n).  The pressured arm's cap; without it AND
#                  without HOG_GB the pressure may never come and the relief has nothing to do (the run still
#                  proves every request answers).
#   VRAM_GB        (optional) the card's VRAM left to the engine: a lowmem_holder.cu process takes the rest
#   LANES          the conversations at once (--parallel N; default 4).  The relief needs N >= 2 - serve_multi's
#                  walk only runs with several conversations, and it needs idle ones to give back (N-1 victims).
#   MAXNEW         the tokens each answers (default 256)
#   PROMPT_TOKENS  each conversation's prompt length (default 131072; the bigger, the more host K/V each pins and
#                  the more the relief has to give)
#   TOKEN_ID       the prompt's token, repeated (default 1: any in-vocabulary id answers; the content is no matter)
#   HOG_GB         (optional) a RAM hog joined inside the cap once the victims are set (the pressure knob on a big
#                  machine: it takes this much RAM so the engine's pins fail and the relief fires)
#   CTX            --max-context (default 1048576)
#
# The scenario (drive.py): the engine runs --serve --parallel LANES --kv-streaming on with
# SAGUARO_MM3_PAR_STREAM=1 - each conversation its own ring in VRAM and all of it in host memory, the elastic
# host K/V the relief gives back (mm3_model.cu's --parallel KV-streaming mode needs PAR_STREAM, else it drops
# kv_resident and the K/V stay in VRAM where this relief does not reach) - and SAGUARO_MM3_KV_HOST_ELASTIC left
# on (default), SAGUARO_MM3_SLOT_DIR a scratch folder (so a given-back conversation saved reads back from there,
# never the pack's own slots/).  Phase A sets the victims: LANES-1 conversations read a prompt each (concurrently,
# the engine's own --parallel), finish, and sit idle with their elastic host K/V still pinned.  Phase B is the
# pressure: the hog joins the cap, then the LANES'th conversation reads a prompt that grows its host K/V
# (kvh_ensure); inside the cap a pin refuses, the registered walk gives the victims' host K/V back, and the grow
# retries once and lands.  Every request's DONE is waited for; the engine ends on QUIT.
#
# Beforehand: a CLAIM in /tmp/gpu-status, the production service stopped (start it again after); needs sudo -n for
# the RAM cap.  The engine's protocol lines (READY / DONE / ERR) are stdout and the relief's lines are stderr; the
# driver merges both into the run's log so the verdict's greps see every one.
#
# The verdict (printed per arm, then the contrast): every request answered (a DONE per rid), no refusal, no "the
# context is full"; the give-back, pin and refusal lines counted.  Exit 0 when BOTH arms answer every request with
# no refusal - a refused request answers with ERR and never DONE, so the driver's wait catches it.  Whether the
# pressure was enough to make the relief FIRE is the rig's read, not the script's: the pressured arm's give-back
# count above the free arm's (ideally > 0 vs 0) is the proof; if pressured is 0, give it a tighter RAM_GB / HOG_GB.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PACK=${1:?usage: run.sh PACK EXE [RAM_GB] [VRAM_GB] [LANES] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID] [HOG_GB] [CTX]}
EXE=${2:?usage: run.sh PACK EXE [RAM_GB] [VRAM_GB] [LANES] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID] [HOG_GB] [CTX]}
RAM_GB=${3:-}; VRAM_GB=${4:-}; LANES=${5:-4}; MAXNEW=${6:-256}; PROMPT_TOKENS=${7:-131072}; TOKEN_ID=${8:-1}
HOG_GB=${9:-}; CTX=${10:-1048576}
OUT=$HERE/out; mkdir -p "$OUT"
EXE=$(readlink -f "$EXE"); PACK=$(readlink -f "$PACK")
[ -x "$EXE" ] || { echo "no engine at $EXE"; exit 2; }
[ -d "$PACK" ] || { echo "no pack at $PACK"; exit 2; }
[ "$LANES" -ge 2 ] 2>/dev/null || { echo "LANES must be >= 2 (the relief needs serve_multi's idle conversations); got $LANES"; exit 2; }

# the driver (written once beside this script): the serve loop's own stdin/stdout protocol, no server, no ports
cat > "$HERE/drive.py" <<'PYEOF'
#!/usr/bin/env python3
"""scratch/kvp-mm3/drive.py - one engine run for run.sh: the serve loop's own stdin/stdout protocol.

Phase A sets the relief's victims: LANES-1 conversations read a prompt each (concurrently, the engine's own
--parallel), finish, and sit idle with their elastic host K/V still pinned - what the relief gives back.  Phase B
is the pressure: with --hog, a RAM hog joins the cap once the victims are set, then the LANES'th conversation reads
a prompt that grows its host K/V (kvh_ensure); inside the cap a pin refuses, the registered walk gives the victims'
host K/V back, and the grow retries once.  The engine's stdout (READY / DONE / ERR) and stderr (the relief's
give-back and pin lines, the refusal's numbers) are merged into --log so the verdict's greps see every line; the
protocol lines are also echoed here.  Every request's DONE is waited for; the engine is ended with QUIT."""
import argparse, os, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--pack", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--lanes", type=int, default=4)
ap.add_argument("--maxnew", type=int, default=256)
ap.add_argument("--prompt", type=int, default=131072)
ap.add_argument("--token", type=int, default=1)
ap.add_argument("--hog", type=float, default=0.0)
ap.add_argument("--ctx", type=int, default=1048576)
a = ap.parse_args()

done, lines = {}, []
lock = threading.Lock()

def reader(p, logf):
    # stdout and stderr are merged (stderr=STDOUT), so every protocol AND relief line arrives here
    for line in p.stdout:
        line = line.rstrip("\n")
        with lock:
            lines.append(line)
            try:
                logf.write(line + "\n"); logf.flush()
            except Exception:
                pass
            if line.startswith("DONE "):
                parts = line.split()
                if len(parts) > 1:
                    done[parts[1]] = line
            if (line.startswith(("READY", "ERR")) or "of pinned host K / V back to" in line
                    or "MB more host K / V" in line or "more pinned host K / V" in line
                    or "the context is full" in line):
                print(line, flush=True)

def wait_rid(rid, t0, limit):
    while time.time() - t0 < limit:
        with lock:
            if rid in done:
                return True
        time.sleep(1)
    return False

def main():
    t0 = time.time()
    with open(a.log, "w") as logf:
        p = subprocess.Popen([a.exe, "--pack", a.pack, "--serve", "--parallel", str(a.lanes),
                              "--max-context", str(a.ctx), "--kv-streaming", "on"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        th = threading.Thread(target=reader, args=(p, logf), daemon=True)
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
        victims = max(0, a.lanes - 1)   # the idle conversations the relief gives back (LANES-1 of them)
        ok = True
        # phase A: the victims - LANES-1 conversations read a prompt each, concurrently, then sit idle pinned
        for k in range(1, victims + 1):
            p.stdin.write(f"GEN {a.maxnew} rid={1000 + k} {ids}\n")
            p.stdin.flush()
        for k in range(1, victims + 1):
            if not wait_rid(str(1000 + k), time.time(), 1800):
                print(f"phase A: victim {1000 + k} never answered", flush=True)
                ok = False
        # phase B: the pressure - the hog joins the cap, then the LANES'th conversation grows its host K/V
        if a.hog > 0:
            def hoggo():
                try:
                    b = bytearray(int(a.hog * (1 << 30)))
                    for i in range(0, len(b), 4096):
                        b[i] = 1
                    time.sleep(3600)
                except MemoryError:
                    pass
            threading.Thread(target=hoggo, daemon=True).start()
        grow = 1000 + victims + 1   # the LANES'th conversation's rid - the one whose grow the relief serves
        p.stdin.write(f"GEN {a.maxnew} rid={grow} {ids}\n")
        p.stdin.flush()
        if not wait_rid(str(grow), time.time(), 7200):
            print(f"phase B: grow request {grow} never answered (a refusal answers ERR, never DONE)", flush=True)
            ok = False
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
        print(f"driver: {len(done)} DONE lines; ok={ok}", flush=True)
        return 0 if ok else 1

sys.exit(main())
PYEOF

run_one() {   # run_one NAME MODE - MODE=pressured|free; its log at out/NAME.log, the counts printed
  local NAME=$1 MODE=$2 RC=0
  local LOG=$OUT/$NAME.log SLOTS=$OUT/$NAME-slots
  mkdir -p "$SLOTS"
  local HOLDER=""
  if [ -n "$VRAM_GB" ]; then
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
  # the relief's home config, both arms: --parallel's per-conversation host rows need SAGUARO_MM3_PAR_STREAM=1
  # (mm3_model.cu's --parallel KV-streaming mode), SAGUARO_MM3_KV_HOST_ELASTIC on (default), the slots to scratch
  local MM3ENV=( SAGUARO_MM3_PAR_STREAM=1 SAGUARO_MM3_KV_HOST_ELASTIC=1 SAGUARO_MM3_SLOT_DIR="$SLOTS" )
  local HOG=0
  [ "$MODE" = "pressured" ] && HOG=${HOG_GB:-0}
  echo "== $NAME: mode=$MODE RAM_GB=${RAM_GB:-none}(pressured) VRAM_GB=${VRAM_GB:-none} lanes=$LANES ctx=$CTX prompt=$PROMPT_TOKENS hog=${HOG}(pressured)"
  local DRV=( python3 "$HERE/drive.py" --exe "$EXE" --pack "$PACK" --log "$LOG" --lanes "$LANES"
              --maxnew "$MAXNEW" --prompt "$PROMPT_TOKENS" --token "$TOKEN_ID" --ctx "$CTX" --hog "$HOG" )
  if [ "$MODE" = "pressured" ] && [ -n "$RAM_GB" ]; then
    # the engine (and the driver with it) in a MemoryMax scope, as lowmem_sim.sh's slice; LimitMEMLOCK for the pins
    sudo -n systemd-run --scope -q -u "kvp-mm3-$NAME" -p "MemoryMax=${RAM_GB}G" -p LimitMEMLOCK=infinity \
      env "${MM3ENV[@]}" "${DRV[@]}" || RC=$?
  else
    env "${MM3ENV[@]}" "${DRV[@]}" || RC=$?
  fi
  [ -n "$HOLDER" ] && kill "$HOLDER" 2>/dev/null
  echo "-- $NAME: driver rc=$RC; the log's lines:"
  echo "   give-backs (relief fired): $(grep -c 'of pinned host K / V back to' "$LOG" 2>/dev/null)"
  echo "   pins landed:               $(grep -c 'MB more host K / V' "$LOG" 2>/dev/null)"
  echo "   refusals (with numbers):   $(grep -c 'more pinned host K / V' "$LOG" 2>/dev/null)"
  echo "   context full:              $(grep -c 'the context is full' "$LOG" 2>/dev/null)"
  echo "   ERR lines:                 $(grep -cE '(^| )ERR ' "$LOG" 2>/dev/null)"
  echo "   DONE rids:                 $(grep -oE 'DONE [0-9]+ ' "$LOG" 2>/dev/null | awk '{print $2}' | tr '\n' ' ')"
  grep -E 'of pinned host K / V back to|more pinned host K / V|the context is full' "$LOG" 2>/dev/null | head -6 | sed 's/^/   /'
  if [ "$MODE" = "pressured" ] && [ -n "$RAM_GB" ]; then
    local SL=/sys/fs/cgroup/system.slice/kvp-mm3-"$NAME".scope
    if [ -d "$SL" ]; then
      echo "   cgroup: peak $(cat "$SL/memory.peak" 2>/dev/null) cur $(cat "$SL/memory.current" 2>/dev/null)"
      echo "   cgroup events: $(tr '\n' ' ' < "$SL/memory.events" 2>/dev/null)"
    fi
  fi
  return $RC
}

RC_ALL=0
run_one pressured pressured || RC_ALL=1
echo
run_one free free || RC_ALL=1
echo
GB_P=$(grep -c 'of pinned host K / V back to' "$OUT/pressured.log" 2>/dev/null)
GB_F=$(grep -c 'of pinned host K / V back to' "$OUT/free.log" 2>/dev/null)
if [ $RC_ALL -eq 0 ]; then
  echo "VERDICT: every request answered in both arms, no refusal, no 'the context is full'.  The relief's proof is"
  echo "  the give-back contrast: pressured arm ${GB_P:-0} give-back line(s), free arm ${GB_F:-0}."
  echo "  pressured > free (ideally pressured > 0, free 0): the relief fired under RAM pressure and stayed inert"
  echo "  without it - context-wins-over-caches, the walk mm3_main.cpp's serve_multi registers, the give-back"
  echo "  mm3_model.cu's kvh_release_conv.  If pressured is 0 the rig's pressure was not enough to make a pin"
  echo "  refuse: give the pressured arm a tighter RAM_GB / HOG_GB and rerun (the relief only fires on a refusal)."
else
  echo "VERDICT: a request went unanswered, or was refused / hit 'the context is full' - the logs above say which"
  echo "  arm and why.  A refusal answers ERR (never DONE), so the driver's wait caught it; the refusal's line"
  echo "  carries the numbers (what was wanted, what the caches gave) - step 1's kvh_ensure."
fi
exit $RC_ALL