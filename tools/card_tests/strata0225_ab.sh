#!/usr/bin/env bash
# tools/card_tests/strata0225_ab.sh - the card A/B for the exact switches ported from upstream Strata 0.2.25
# (SAGUARO_SMALL_UNR, SAGUARO_DEQUANT_SIDE, SAGUARO_PLE_COMPACT, SAGUARO_PLE_COPY_STREAM; docs/SETTINGS.md, "Qwen
# engine: exact switches from upstream Strata 0.2.25").  All four are off by default; this measures whether each one
# earns a default on the card it runs on.  It measures, it does not decide.
#
#   CFG=/opt/llm/saguaro/configs/<model>.json EXE=<build>/qfn/saguaro-qfn ./tools/card_tests/strata0225_ab.sh
#   ... --dry-run                 the plan only (arms, runs, test configs), nothing started
#   ... --report-only --out DIR   the table from a finished run's folder
#
# Env: PAIRS (3), DEPTHS (1024,8192,32768: decode after each depth's read; the 8K / 32K reads are the prompt-path
# switches' numbers), DECODE (256), SWITCHES (space separated arms; an arm is NAME=value[+NAME=value]), QFN_BUILD (a
# build dir: its parity targets run first - gemm_dequant_side_parity, ple_iq4nl_dequant_test), OUT (the run's folder,
# default ${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-ab/strata0225-<time>), PLE_IO (mmap: the PLE_COMPACT arms need the
# n-gram table in memory, so BOTH arms of those switches run with --ple-io $PLE_IO; the other arms keep the config's).
#
# Every run is a fresh engine (tools/qfn/speed.py: load, then for each depth one fresh prompt read and answered
# greedily).  Per switch PAIRS pairs, the order rotated by pair (off-on, on-off, ...) so a warming card favours no arm;
# one NOISE arm (unset against unset) is the floor.  The table: the median on/off ratio of prompt and decode tok/s per
# depth, and the identity gate - every pair's greedy answers must hash the same in both arms (the NOISE arm says
# whether this config repeats at all).  SAGUARO_SMALL_UNR's on-arm also runs SAGUARO_MMVF_CHECK=1's in-kernel compare
# in a separate run and greps its "0 differ" line.
#
# What it touches: a TEST COPY of CFG per arm (its own --session-dir under OUT, removed after the arm, exe=EXE); the
# live config, log and sessions are only read.  It refuses to start while any compute process holds a GPU (the live
# server must be unloaded first) - the GPU claim (/tmp/gpu-status CLAIM line) and the clock lock (llm-gpu-clocks
# lock: every multi-card measurement is clock-locked) are the operator's, before the start.
set -u -o pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PAIRS=${PAIRS:-3}
DEPTHS=${DEPTHS:-1024,8192,32768}
DECODE=${DECODE:-256}
PLE_IO=${PLE_IO:-mmap}
SWITCHES=${SWITCHES:-"SAGUARO_SMALL_UNR=3 SAGUARO_DEQUANT_SIDE=1 SAGUARO_PLE_COMPACT=1 SAGUARO_PLE_COMPACT=1+SAGUARO_PLE_COPY_STREAM=1"}
OUT=${OUT:-${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-ab/strata0225-$(date -u +%Y%m%d-%H%M%S)}
DRY=0; REPORT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --report-only) REPORT=1; shift ;;
    --out) OUT=${2:?--out DIR}; shift 2 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 1 ;;
  esac
done
PY=$ROOT_DIR/.venv/bin/python; [ -x "$PY" ] || PY=python3
mkdir -p "$OUT"

report() {
  "$PY" - "$OUT" <<'PY'
import json, pathlib, statistics, sys
out = pathlib.Path(sys.argv[1])
runs = {}
for f in sorted(out.glob("run-*.json")):
    try: d = json.loads(f.read_text())
    except Exception: continue
    _, arm, pair, side = f.stem.split("-", 3)
    runs.setdefault(arm, {}).setdefault(int(pair), {})[side] = d
def per_depth(d):
    return {r["depth"]: r for r in d.get("runs", [])}
print("\nswitch                                         depth   prompt on/off  decode on/off  identity")
for arm in sorted(runs):
    pairs = runs[arm]
    depths = sorted({dep for p in pairs.values() for s in p.values() for dep in per_depth(s)})
    for dep in depths:
        pr, dr, same, n = [], [], 0, 0
        for p in pairs.values():
            if "on" not in p or "off" not in p: continue
            a, b = per_depth(p["on"]).get(dep), per_depth(p["off"]).get(dep)
            if not a or not b: continue
            n += 1
            if a.get("prompt_tok_s") and b.get("prompt_tok_s"): pr.append(a["prompt_tok_s"] / b["prompt_tok_s"])
            if a.get("decode_tok_s") and b.get("decode_tok_s"): dr.append(a["decode_tok_s"] / b["decode_tok_s"])
            same += a.get("ids_sha1") == b.get("ids_sha1")
        f = lambda v: "%.3f (%d)" % (statistics.median(v), len(v)) if v else "-"
        ident = "no pairs" if n == 0 else ("IDENTICAL" if same == n else "DIFFERS %d/%d" % (n - same, n))
        print("%-46s %6d   %-13s  %-13s  %s" % (arm, dep, f(pr), f(dr), ident))
for f in sorted(out.glob("check-*.log")):
    lines = [l for l in f.read_text(errors="replace").splitlines() if "mmvf check" in l]
    print("%s: %s" % (f.name, lines[-1] if lines else "NO 'mmvf check' LINE (the switch did not run?)"))
for f in sorted(out.glob("parity-*.log")):
    t = f.read_text(errors="replace").strip().splitlines()
    print("%s: %s" % (f.name, t[-1] if t else "(empty)"))
PY
}
[ "$REPORT" = 1 ] && { report; exit 0; }

CFG=${CFG:?CFG=<the model config json>}
EXE=${EXE:?EXE=<the saguaro-qfn binary to test>}
[ -x "$EXE" ] || { echo "EXE $EXE is not an executable"; exit 1; }
SET=$ROOT_DIR/tools/qfn/kl-set.json

# arm name (file-safe) and its env assignments
arm_name() { echo "$1" | tr '=+' '__'; }
ARMS="NOISE $SWITCHES"
echo "strata0225 A/B: config $CFG, exe $EXE, $PAIRS pairs, depths $DEPTHS, decode $DECODE, out $OUT"
echo "arms: $ARMS"
echo "runs: $(( $(echo $ARMS | wc -w) * PAIRS * 2 )) engine loads (+1 MMVF check run)"
[ "$DRY" = 1 ] && exit 0

if command -v nvidia-smi >/dev/null && [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then
  echo "a compute process holds a GPU (nvidia-smi --query-compute-apps): unload the live server first"; exit 1
fi

if [ -n "${QFN_BUILD:-}" ]; then   # the kernel-level parity targets first (synthetic, seconds)
  for t in gemm_dequant_side_parity ple_iq4nl_dequant_test; do
    b=$(find "$QFN_BUILD" -name "$t" -type f -perm -u+x | head -1)
    if [ -n "$b" ]; then "$b" > "$OUT/parity-$t.log" 2>&1; echo "parity $t: exit $?"; else echo "parity $t: not built in $QFN_BUILD"; fi
  done
fi

# a test copy of the config: exe, its own session dir, --ple-io for the PLE arms
mkcfg() {   # mkcfg <arm> <side> -> path
  "$PY" - "$CFG" "$EXE" "$OUT" "$1" "$2" "$PLE_IO" <<'PY'
import json, sys, pathlib
cfg, exe, out, arm, side, ple_io = sys.argv[1:]
c = json.load(open(cfg))
c["exe"] = exe
a = list(c.get("args", []))
sess = str(pathlib.Path(out) / ("sessions-%s-%s" % (arm, side)))
if "--session-dir" in a: a[a.index("--session-dir") + 1] = sess
else: a += ["--session-dir", sess]
if "PLE_COMPACT" in arm:
    if "--ple-io" in a: a[a.index("--ple-io") + 1] = ple_io
    else: a += ["--ple-io", ple_io]
c["args"] = a
p = pathlib.Path(out) / ("cfg-%s-%s.json" % (arm, side))
p.write_text(json.dumps(c, indent=1))
print(p)
PY
}

run_arm() {   # run_arm <arm> <pair> <side>
  local arm=$1 pair=$2 side=$3 name; name=$(arm_name "$arm")
  local res="$OUT/run-$name-$pair-$side.json"
  [ -s "$res" ] && { echo "skip $res (done)"; return; }
  local cfg; cfg=$(mkcfg "$name" "$side") || exit 1
  local envs=()
  for k in SAGUARO_SMALL_UNR SAGUARO_DEQUANT_SIDE SAGUARO_PLE_COMPACT SAGUARO_PLE_COPY_STREAM SAGUARO_MMVF_CHECK; do envs+=(-u "$k"); done
  if [ "$side" = on ] && [ "$arm" != NOISE ]; then
    for kv in $(echo "$arm" | tr '+' ' '); do envs+=("$kv"); done
  fi
  echo "== $arm pair $pair $side"
  env "${envs[@]}" "$PY" "$ROOT_DIR/tools/qfn/speed.py" --config "$cfg" --set "$SET" --out "$res" \
      --depths "$DEPTHS" --decode "$DECODE" || echo "run failed: $res (see its .engine.log)"
  rm -rf "${OUT:?}/sessions-$name-$side"
}

for pair in $(seq 1 "$PAIRS"); do
  i=0
  for arm in $ARMS; do
    i=$((i + 1))
    if [ $(( (pair + i) % 2 )) = 0 ]; then run_arm "$arm" "$pair" off; run_arm "$arm" "$pair" on
    else run_arm "$arm" "$pair" on; run_arm "$arm" "$pair" off; fi
  done
done

# SAGUARO_SMALL_UNR's in-kernel compare: the fast and the plain loop on the same data, every accumulator, at exit
if echo "$SWITCHES" | grep -q SAGUARO_SMALL_UNR; then
  cfg=$(mkcfg check on)
  env SAGUARO_SMALL_UNR=3 SAGUARO_MMVF_CHECK=1 "$PY" "$ROOT_DIR/tools/qfn/speed.py" --config "$cfg" --set "$SET" \
      --out "$OUT/check-mmvf.json" --depths 1024 --decode 64 > /dev/null 2>&1
  cp "$OUT/check-mmvf.engine.log" "$OUT/check-mmvf.log" 2>/dev/null
  rm -rf "${OUT:?}/sessions-check-on"
fi
report
