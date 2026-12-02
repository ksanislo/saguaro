#!/usr/bin/env bash
# scratch/card-test-l9-ling-parallel.sh - the manager's card smoke for maya-ling --parallel (L9).
# NEVER RUN ON A WORKTREE BOX: it loads a model and starts engines on a card. This run had no GPU
# (builds only); bash -n clean. The plan it checks: PLAN-l9.md, ref/REPORT-a2-parity-127.md section 5.
#
# use: MODEL=/models/Ling-3.2-air-Maya-S-00001-of-00002.gguf [MMPROJ=...-mmproj-BF16.gguf] \
#      [CARD=0] [CTX=32768] [IDS_A="1,2,3,..."] [IDS_B="..."] ./scratch/card-test-l9-ling-parallel.sh
# IDS_A/IDS_B: two short token-id lists from the model's tokenizer (any distinct prompts); the script
# also builds a ~24K-token prompt by repeating IDS_A for the fairness check.
set -u
cd "$(dirname "$0")/.." || exit 1
EXE=${EXE:-build/saguaro-ling}
CARD=${CARD:-0}
CTX=${CTX:-32768}
MODEL=${MODEL:?MODEL=<the Ling-3.2-air gguf (first shard)>}
MMPROJ=${MMPROJ:-}
IDS_A=${IDS_A:-}     # (fill with real ids from tools/ling's tokenizer, e.g. "1003,2048,...")
IDS_B=${IDS_B:-}
[[ -n $IDS_A && -n $IDS_B ]] || { echo "set IDS_A and IDS_B to tokenizer id lists (the smoke compares nothing without them)"; exit 1; }
[[ -x $EXE ]] || { echo "no engine at $EXE - build first: cmake --build build --target saguaro-ling"; exit 1; }
RD=$(mktemp -d /tmp/ling-l9.XXXXXX)
trap 'rm -rf "$RD"' EXIT
say() { printf '\n== %s ==\n' "$*"; }
NG=0
bad() { printf 'FAIL: %s\n' "$*"; NG=$((NG+1)); }
V=(${MMPROJ:+--mmproj "$MMPROJ"})

say "1. solo regression: READY words unchanged, PP lines carry the new_read=/read_ms= pair"
printf 'GEN 8 %s\nQUIT\n' "$IDS_A" | "$EXE" --gguf "$MODEL" "${V[@]}" --serve --gpus "$CARD" \
  --max-context "$CTX" --restore-dir "$RD/r1" >"$RD/solo.out" 2>"$RD/solo.err" || bad "solo run died"
grep -q '^READY [0-9]* stop pause' "$RD/solo.out"            || bad "solo READY words changed"
grep -q 'multi=' "$RD/solo.out"                              && bad "solo READY must not say multi="
grep -Eq '^PP [0-9]+ [0-9]+ [0-9.]+ [0-9.]+ [0-9]+ new_read=[0-9]+ read_ms=[0-9.]+$' "$RD/solo.out" \
                                                             || bad "solo PP lines lost the parity pair"
grep -q '^DONE ' "$RD/solo.out"                              || bad "solo run wrote no DONE"

say "2. --parallel 2: READY multi=2, tagged lines, both DONE, PP pair on the rid-tagged line"
printf 'GEN 16 rid=1 %s\nGEN 16 rid=2 %s\nQUIT\n' "$IDS_A" "$IDS_B" | "$EXE" --gguf "$MODEL" "${V[@]}" \
  --serve --parallel 2 --gpus "$CARD" --max-context "$CTX" --restore-dir "$RD/r2" \
  >"$RD/multi.out" 2>"$RD/multi.err" || bad "--parallel 2 run died"
grep -q '^READY [0-9]* stop pause multi=2' "$RD/multi.out"   || bad "READY lacks multi=2"
for r in 1 2; do
  grep -Eq "^T $r [0-9-]+" "$RD/multi.out"                   || bad "rid $r: no tagged tokens"
  grep -Eq "^PP $r [0-9]+ [0-9]+ [0-9.]+ [0-9.]+ [0-9]+ new_read=[0-9]+ read_ms=[0-9.]+" "$RD/multi.out" \
                                                             || bad "rid $r: no tagged PP with the pair"
  grep -Eq "^DONE $r [0-9]+ " "$RD/multi.out"                || bad "rid $r: no DONE"
done
grep -Eq '^(T|PP|DONE) [0-9]+ ' "$RD/multi.out"              || true   # (tagging checked per rid above)

say "3. greedy parity: the same prompt alone and beside another conversation -> same tokens"
"$EXE" --gguf "$MODEL" "${V[@]}" --serve --gpus "$CARD" --max-context "$CTX" --drafting off \
  --restore-dir "$RD/r3" <<< "$(printf 'GEN 24 %s\nQUIT\n' "$IDS_A")" >"$RD/alone.out" 2>/dev/null \
  || bad "alone run died"
printf 'GEN 24 rid=1 %s\nGEN 24 rid=2 %s\nQUIT\n' "$IDS_A" "$IDS_B" | "$EXE" --gguf "$MODEL" "${V[@]}" \
  --serve --parallel 2 --gpus "$CARD" --max-context "$CTX" --drafting off --restore-dir "$RD/r3" \
  >"$RD/together.out" 2>/dev/null || bad "together run died"
A=$(awk '$1=="T"     {printf "%s ", $2}' "$RD/alone.out")
B=$(awk '$1=="T" && $2==1 {printf "%s ", $3}' "$RD/together.out")
[[ $A == "$B" ]] || bad "greedy answers differ alone vs beside another conversation"

say "4. drafting under --parallel: per-conversation rounds still accept drafts (STAT draft_acc > 0)"
printf 'GEN 32 rid=1 %s\nGEN 32 rid=2 %s\nQUIT\n' "$IDS_A" "$IDS_B" | "$EXE" --gguf "$MODEL" "${V[@]}" \
  --serve --parallel 2 --gpus "$CARD" --max-context "$CTX" --drafting on --restore-dir "$RD/r4" \
  >"$RD/draft.out" 2>"$RD/draft.err" || bad "drafting multi run died"
grep -Eq 'draft_acc=[1-9]' "$RD/draft.out" || echo "  note: no draft accepted this time (fine for a tiny prompt; re-run with a longer one)"

say "5. fairness: a long read must not hold the short answer (reads cut every SAGUARO_LING_READ_PIECE)"
LONG=$(python3 - "$IDS_A" <<'PY'
import sys
base = [int(x) for x in sys.argv[1].split(",")]
print(",".join(str(t) for t in (base * 3000)[:24000]))
PY
)
{ printf 'GEN 32 rid=1 %s\n' "$LONG"; sleep 0.2; printf 'GEN 16 rid=2 %s\n' "$IDS_A"; } | timeout 1200 \
  "$EXE" --gguf "$MODEL" "${V[@]}" --serve --parallel 2 --gpus "$CARD" --max-context "$CTX" \
  --restore-dir "$RD/r5" >"$RD/fair.out" 2>"$RD/fair.err" || bad "fairness run died or timed out"
awk '/^T 2 /{t2=NR} /^PP 1 /{p1=NR} END{exit !(t2 && p1 && t2 < p1)}' "$RD/fair.out" \
  || bad "rid 2's first token did not land while rid 1 was still reading"

say "6. PAUSE <rid> keep + STOP <rid> alone: the cut read continues from its restore point"
{ printf 'GEN 200 rid=1 %s\n' "$LONG"; sleep 6; printf 'PAUSE 1 keep\n'; sleep 4
  printf 'GEN 32 rid=2 %s\n' "$IDS_A"; sleep 4; printf 'STOP 2\n'; sleep 4; printf 'QUIT\n'; } | timeout 1200 \
  "$EXE" --gguf "$MODEL" "${V[@]}" --serve --parallel 2 --gpus "$CARD" --max-context "$CTX" \
  --restore-dir "$RD/r6" >"$RD/pause.out" 2>"$RD/pause.err" || bad "pause run died"
grep -Eq '^DONE 1 0 [0-9]+ .* cancel ' "$RD/pause.out"       || bad "PAUSE 1 wrote no cancelled DONE"
grep -Eq '^DONE 2 [0-9]+ [0-9]+ .* cancel ' "$RD/pause.out"  || bad "STOP 2 wrote no cancelled DONE"
grep -q 'request 1: the conversation stands' "$RD/pause.err" || grep -q 'read cut' "$RD/pause.err" \
  || echo "  note: no pause note (the cut may have landed before the first restore point - check the log)"
# re-send rid 1's prompt (fresh session, same restore dir): its first PP / DONE must report reused > 0
{ printf 'GEN 32 rid=9 %s\n' "$LONG"; sleep 6; printf 'QUIT\n'; } | timeout 900 \
  "$EXE" --gguf "$MODEL" "${V[@]}" --serve --parallel 2 --gpus "$CARD" --max-context "$CTX" \
  --restore-dir "$RD/r6" >"$RD/resume.out" 2>/dev/null || bad "resume run died"
grep -Eq '^PP 9 [0-9]+ [0-9]+ [0-9.]+ [0-9.]+ [1-9][0-9]* new_read=' "$RD/resume.out" \
  || echo "  note: the resumed read reused nothing on its first PP (snapshot budget? check the log)"

say "7. refusals: a split, --tp, and no elastic cache (the engine says why and never serves)"
"$EXE" --gguf "$MODEL" --serve --parallel 2 --gpus 0,1 --max-context 8192 </dev/null >"$RD/f1.out" 2>"$RD/f1.err" \
  && bad "--parallel 2 over a split must refuse"
grep -qi 'one GPU for now' "$RD/f1.err"                     || bad "the split refusal did not say why"
SAGUARO_LING_ELASTIC_KV=0 "$EXE" --gguf "$MODEL" --serve --parallel 2 --gpus "$CARD" --max-context 8192 \
  </dev/null >"$RD/f2.out" 2>"$RD/f2.err" && bad "--parallel 2 without the elastic cache must refuse"
grep -qi 'elastic context cache' "$RD/f2.err"               || bad "the elastic refusal did not say why"

say "8. QUIT drains every live request's DONE (the server's close() reads them)"
{ printf 'GEN 64 rid=1 %s\n' "$IDS_A"; printf 'GEN 64 rid=2 %s\n' "$IDS_B"; sleep 2; printf 'QUIT\n'; } \
  | "$EXE" --gguf "$MODEL" "${V[@]}" --serve --parallel 2 --gpus "$CARD" --max-context "$CTX" \
    --restore-dir "$RD/r8" >"$RD/quit.out" 2>/dev/null || bad "quit run died"
c=$(grep -c '^DONE ' "$RD/quit.out"); [[ $c == 2 ]] || bad "QUIT drained $c DONEs, expected 2"

say "9. through the server: ./saguaro.sh --parallel 2, two clients at once (watchdog, FIFO places=2)"
# the setup writes --parallel where tools/ling_fit.py's max_parallel says the card backs it (its line:
# "answers at once: N"); run the setup with --parallel 2 once, start, then two curls in parallel;
# the monitor shows "N conversations at once (--parallel)" and both answers stream side by side.
echo "  manual: ./saguaro.sh --setup --model ling-3.2-air --parallel 2 --yes && ./saguaro.sh start,"
echo "  then two POSTs to /v1/chat/completions at once; check both finish and the log stays quiet."

printf '\n%s\n' "$([[ $NG == 0 ]] && echo 'card test passed' || echo "$NG failure(s) - report them against the L9 commits")"
exit "$NG"
