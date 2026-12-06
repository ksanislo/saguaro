#!/usr/bin/env bash
# tools/card_tests/lowmem_sim.sh - a small machine on a big one: setup + serve + read + answer + an "IDE" hog.
# usage: lowmem_sim.sh <ram_gb> <vram_gb> <install_dir> [scenario_name]
# Needs: the install_dir a stock checkout (./saguaro.sh), systemd-run with a memory controller (user or sudo -n),
# curl, python3; stress-ng optional (python hog otherwise); for VRAM < the card: torch (HIP/CUDA) in HOLDER_PY.
# Mandatory on a shared machine: read /tmp/gpu-status, append a CLAIM, stop the production service first.
set -u
RAM=${1:?ram_gb}; VRAM=${2:?vram_gb}; DIR=${3:?install dir}; NAME=${4:-r${1}v${2}}
PORT=${PORT:-8091}; CARD_GB=${CARD_GB:-16}; HOLDER_PY=${HOLDER_PY:-$DIR/.venv/bin/python}; SWAPMAX=${SWAPMAX:-512M}
OUT=${OUT:-$HOME/scratch/lowmem/$NAME}; mkdir -p "$OUT"; cd "$DIR" || exit 2
SR=(systemd-run --user --scope --quiet); systemd-run --user --scope --quiet -p MemoryMax=1G true 2>/dev/null || SR=(sudo -n systemd-run --scope --quiet --uid="$(id -u)" --gid="$(id -g)")
export SAGUARO_SIM_RAM_GB=$RAM SAGUARO_SIM_VRAM_GB=$VRAM
UNIT=lowmem-$NAME

echo "== setup (the question, then --yes's pick)"; log=$OUT/setup.log
# 1: the interactive question text (answers piped: Enter takes the recommended one) 2: the stock --yes path
yes '' | timeout 900 ./saguaro.sh --setup --no-start --plain ${SETUP_ARGS:-} >"$log" 2>&1
grep -n -i -E "simulating|How much of this computer|RAM for Saguaro|recommended|warn|will not|cannot|chosen|model:" "$log" | head -40
CFG=$(ls -t configs/*.json 2>/dev/null | head -1); echo "config: $CFG"
python3 - "$CFG" <<'P' | tee "$OUT/config-knobs.txt"
import json,sys
c=json.load(open(sys.argv[1])); s=json.dumps(c)
import re
print("model:", c.get("model_name")); print("installer.ram_budget_gib:", (c.get("installer") or {}).get("ram_budget_gib"))
for k in ("--resident-budget-gib","--ram-cap-gib"):
    if k in s: print(k, re.findall(k+r'["\s,=:]+([0-9.]+)', s))
for k,v in (c.get("env") or {}).items():
    if re.search(r"RAM_GB|COPY_GB|GIVE_BACK|BUDGET", k): print(k, v)
P

echo "== VRAM holder"; HOLD=$(python3 -c "print(max(0,$CARD_GB-$VRAM))")
if [ "$HOLD" != 0 ]; then
  "$HOLDER_PY" - "$HOLD" >"$OUT/holder.log" 2>&1 <<'P' &
import sys,time,torch
gb=float(sys.argv[1]); x=torch.empty(int(gb*2**30),dtype=torch.uint8,device="cuda"); x.fill_(1); torch.cuda.synchronize()
print("holding",gb,"GB",flush=True); time.sleep(10**6)
P
  HPID=$!; sleep 8; cat "$OUT/holder.log"
fi

echo "== server under MemoryMax=${RAM}G"
"${SR[@]}" -u "$UNIT" -p MemoryMax=${RAM}G -p MemorySwapMax=$SWAPMAX -p MemoryHigh=infinity \
  ./saguaro.sh --port "$PORT" ${SERVE_ARGS:-} >"$OUT/server.log" 2>&1 &
for i in $(seq 1 180); do curl -fs "localhost:$PORT/health" >/dev/null 2>&1 && break; sleep 5; done
curl -fs "localhost:$PORT/health" >/dev/null && echo "STARTED" || echo "NOT STARTED"

ask() { # $1 = label, $2 = prompt text
  python3 - "$PORT" "$1" "$2" "$OUT" <<'P'
import json,sys,time,urllib.request
port,label,text,out=sys.argv[1:5]
body=json.dumps({"model":"x","messages":[{"role":"user","content":text}],"max_tokens":500,"temperature":0,"stream":False}).encode()
t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=1800)); dt=time.time()-t
u=r.get("usage",{}); m=r["choices"][0]["message"]; txt=(m.get("content") or "")+(m.get("reasoning_content") or "")
open(f"{out}/{label}.txt","w").write(txt)
print(label,"seconds",round(dt,1),"prompt",u.get("prompt_tokens"),"completion",u.get("completion_tokens"),"tok/s",round((u.get("completion_tokens") or 0)/dt,1))
print("  answer head:",txt[:200].replace("\n"," "))
P
}
FILL=$(python3 -c "print(' '.join(['The quick brown fox number %d jumps over the lazy dog.'%i for i in range(700)]))")
ask read8k "Here is a long text.\n$FILL\nIn one sentence: what animal jumps over what?; then write a 400-word story about a lighthouse keeper."
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/app.slice/$UNIT.scope; [ -d "$CG" ] || CG=$(systemctl --user show -p ControlGroup "$UNIT.scope" 2>/dev/null | sed 's/.*=/\/sys\/fs\/cgroup/')
echo "peak after read: $(cat $CG/memory.peak 2>/dev/null) swap: $(cat $CG/memory.swap.peak 2>/dev/null)"

echo "== IDE hog inside the same budget"
HOGGB=$(python3 -c "print(max(1,int($RAM*0.125)))")
"${SR[@]}" --scope -p MemoryMax=${RAM}G true >/dev/null 2>&1   # (the hog joins the server's cgroup below)
( echo $$ > "$CG/cgroup.procs" 2>/dev/null; exec python3 -c "
b=bytearray($HOGGB*2**30)
for i in range(0,len(b),4096): b[i]=1
import time; time.sleep(120)" ) &
HOG=$!; sleep 5
ask hog500 "Write a 400-word story about a desert cactus."
kill $HOG 2>/dev/null
echo "peak: $(cat $CG/memory.peak 2>/dev/null) swap peak: $(cat $CG/memory.swap.peak 2>/dev/null)"; grep -E "oom|max" "$CG/memory.events" 2>/dev/null
journalctl --user --since -30min 2>/dev/null | grep -i -E "oom|killed" | tail -3
grep -i -E "give.?back|gave|RAM tier|resident" "$OUT/server.log" | tail -8

echo "== stop"; systemctl --user stop "$UNIT.scope" 2>/dev/null || sudo -n systemctl stop "$UNIT.scope"
[ -n "${HPID:-}" ] && kill "$HPID" 2>/dev/null
echo "outputs in $OUT"
