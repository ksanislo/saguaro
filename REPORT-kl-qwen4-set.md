# REPORT-kl-qwen4-set.md - tools/qfn/kl.py usable for Qwen4 on any host; the frozen set; the P40 KL gate for SAGUARO_SM61_EXPERT_GRP owed to the manager

Plan: PLAN-kl-qwen4-set.md (base int-1310b, HEAD 482bf006e0). Two commits carry the work: bdb5b633a8 (tools/qfn/kl.py)
and c9738fe440 (tools/qfn/kl-set-qwen4.json); this report is force-added past the shared info/exclude that names
REPORT-*.md, the house way. No GPU, no engine, no card time: every check here is CPU-only. No sub-agents, no questions
asked, relative paths only, no cd, no git stash, no git add -A; scratch files and command output under scratch/.

## 1. What changed

### tools/qfn/kl.py (commit bdb5b633a8)

The build read prompt sources from mangonel-only paths and hard-coded one model's chat-boundary ids, so it could not
run on any other host or for Qwen4. Fixed, per the plan:

- **Prompt sources from files IN THE REPO, fixed lists.** The mangonel paths are gone: /data/llm/docs/*.md +
  /data/llm/prompts/h3-director.md.long-version (prose-ops), the llama-swap ANNOTATED yaml (yaml-config),
  /data/llm/logs/strata/*.md (prose-notes). In their place, module-level fixed lists - every host at a commit builds
  the same set: OPS_DOCS = docs/USING.md, SETUP.md, TUNING.md, TROUBLESHOOTING.md, MONITOR.md, SPEEDS.md,
  BENCHMARKS.md; YAML_DOCS = .github/workflows/tests.yml, macos.yml, windows.yml, badges.yml; NOTE_DOCS =
  DESIGN-qwen4-dflash2.md, DESIGN-qwen4-dflash2-metal.md, docs/design/burst-edit.md, docs/design/kv-vram-elastic.md.
  code-cpp keeps engines/qfn/src/program/generate.cpp from line 11900 (in the repo all along); code-py now reads the
  repo's serve/server.py (engines/qfn/serve/server.py went with the prunes - 3b064de7d9).
- **Chat-boundary ids read from the model's tokenizer.** The hard-coded IM_START, IM_END = 248045, 248046 are gone;
  cmd_build reads them from the tokenizer's own token table (special_tokens["<|im_start|>"] / ["<|im_end|>"]) and
  refuses a tokenizer without them; doc_prompt / agent_prompt / cuts take them as parameters. The Qwen4 pack
  tokenizer carries 248045 / 248046 too (checked from the pinned GGUF's metadata - §2), the same tail the old
  hard-code assumed, but the set is now right by construction for any pack. The set records im_start / im_end and
  cmd_run passes SAGUARO_LOGPOS_EXTRA from them (the engine's own default, generate.cpp:26397, is 248046 - Qwen3.8's
  id; the logpos extra column now follows the model either way).
- **--tokenizer option** on build (default: $QFN_TOKENIZER or the Qwen3.8-Flash-Next pack path - the lead's box
  behaves as before; any other host, or Qwen4, names the pack's tokenizer dir).
- **The reference tokenizer.** tokenizer() now reads the pack dir with tools/strata_tokenizer.py's Tokenizer.from_dir
  - the implementation serve/server.py itself uses (serve/server.py:12722) - instead of the engines/qfn/tools copy,
  which predates the qwen4 pre-tokenizer. The Qwen4 GGUF declares tokenizer.ggml.pre = qwen4 (llama.cpp PR 33626:
  Qwen3.5's split with ignore_merges); the engines/qfn copy would have split it the qwen35 way. from_dir reads the
  pre and the special ids from the pack's tokenizer.json, so a Qwen3.8 pack (pre qwen35) and a Qwen4 pack (pre qwen4)
  both build.
- **The agent transcript reads files that exist in this tree.** Its steps read tools/quant_quality.py, docs/QUANTS.md
  and engines/qfn/serve/server.py - all deleted (f5ec61040b pruned the vendored product's docs/ and tools/,
  3b064de7d9 deleted the dead server), and its grep asked for STRATA_LOGPOS, renamed SAGUARO_LOGPOS in 3e0ef5fd6c
  (the old grep matched nothing in this tree). Now repo-relative and existing: a SAGUARO_LOGPOS grep over
  engines/qfn/src/program/generate.cpp (7 matches) + src/core/verify.cpp (2 - its SAGUARO_LOGPOS_TOPK top-k writer,
  the substring match), generate.cpp 26348-26508 (the read_windows lambda holding the logpos writer),
  verify.cpp 4180-4340 (window_logprobs + commit), include/strata/program/short_reads.hpp 1-66 (the short-read
  windows' description), and tools/qfn/kl.py 1-260 with the scored tail its lines 260-380 (the question is how the
  KL tool turns the logprobs into numbers - kl.py is that tool now). grep() reads utf-8 explicitly (it used the
  locale's default) - determinism across hosts.

### tools/qfn/kl-set-qwen4.json (commit c9738fe440)

The frozen Qwen4 set, built with the Qwen4 pack tokenizer (§2): 6 prompts, 100286 ids, --short-read 1038, topk 64,
im_start 248045 / im_end 248046 recorded. Per prompt (tokens; batched head; scored windows): prose-ops 21054 /
20023 / 1030, code-cpp 29054 / 28023 / 1030, agent-tools 13587 / 12558 / 1028, yaml-config 9485 / 8454 / 1030,
code-py 15053 / 14022 / 1030, prose-notes 12053 / 11022 / 1030. sha256
9006c31fd733e883ab1d7ac816312ddb529336eef3ae86d0a5ab178fa417b9aa. The Qwen3.8 tools/qfn/kl-set.json is untouched.

yaml-config's head shrank from the requested 12000 to 8454: the repo's YAML (the four CI workflows) totals ~9.5K
tokens, and doc_prompt's existing rule ("if len(ids) < head + TAIL: head = len(ids) - TAIL") takes the front - the
split check still passes (the head part stays far above --short-read). Open question 1 below.

## 2. How the Qwen4 tokenizer was built (the plan's "say how")

**The Qwen4 pack tokenizer is not in the repo's tests.** serve/test_qwen4_segments.py skips unless a Mac-side pack
dir exists (/Users/ken/llm/Saguaro-data/...); no vocab.json / merges.txt / token_type.json exists in the tree or in
the git history (the old terminal/ layout's tests/data/qwen4/tokenizer_config.json, added in a0a042d26c, carries the
added-token ids only - 248045 <|im_start|> / 248046 <|im_end|> among them - not the tables).

So it was built the way the setup builds it, on CPU, from the files the setup downloads. The setup (saguaro.py's
qwen4_pack_step / qwen4_tokenizer_step) downloads the pinned GGUF - unsloth/Qwen4-35B-A3B-GGUF @
400b9113d44de8dfb8541a690aebbeaf8f597d3b (tools/qwen4/models.json's gguf pin) - and extracts the tokenizer from its
metadata with strata_tokenizer.extract() (engines/qfn/tools/iq_pack.py:403 for the pack; the runtime path runs the
root tools/strata_tokenizer.py on the same file). The tokenizer metadata is identical in every quant's shard 1; the
smallest quant's shard 1 was taken (UD-IQ1_S, 9,752,076,384 B), and only its **first 64 MB**:

1. scratch/fetch_gguf_head.py HTTP-Range-GETs bytes 0-67108863 of
   https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
   (status 206; the Content-Range's total confirms the file's size against models.json) -> scratch/qwen4-shard1-head.gguf.
   This works because the repo's GGUF readers (tools/gguf_reader.py, engines/qfn/tools/qfn_gguf_reader.py) parse the
   header and the KV metadata and never read tensor data - and the whole tokenizer (tokenizer.ggml.tokens 248320,
   .merges 247587, .token_type, .pre, .eos_token_id, .padding_token_id, tokenizer.chat_template) lives in the KV
   section at the front of the file: all 70 kv pairs parsed within the head (the head also holds the 911 tensor
   infos; nothing past them was needed).
2. The ROOT tools/strata_tokenizer.py's extract() (the reference implementation, the one the runtime path uses) wrote
   scratch/qwen4-pack/tokenizer/: vocab.json, merges.txt, token_type.json, tokenizer.json (pre "qwen4",
   ignore_merges true, special_ids eos 248046 / padding 248044), chat_template.jinja (the GGUF's own).
   Result: pre qwen4, vocab 248320, merges 247587; <|im_start|> 248045, <|im_end|> 248046, <think> 248068,
   </think> 248069.
3. Round trip (encode/decode) over the corpus strings plus numerals / CJK / emoji / combining marks / control bytes /
   a rendered chat prompt: 0 failures.

On any host that ran the setup the same directory already exists - <models>/Qwen4-35B-A3B/pack-<quant>/tokenizer -
and kl.py build --tokenizer takes it directly; no download, no rebuild. (The engines/qfn extract() would write the
same tables with a slightly different tokenizer.json config block; from_dir reads only "pre" and "special_ids",
which both carry, and the pack the setup builds declares pre "qwen4" from the GGUF either way.)

A measurement worth recording: on these tables the qwen4 (ignore_merges) and qwen35 (plain BPE) encodings gave
IDENTICAL ids over every string tested (the corpus file, numerals, unicode, the specials) - the vocabulary is closed
under its own merge reconstruction, so the exact-vocab shortcut never diverges from the merge chain here. The build
uses the declared pre (qwen4) - the same the server's from_dir applies to a Qwen4 pack - so the set is right by
construction regardless. The two models' tokenizers are the same size (248320 / 247587) and the shared prompt heads
encode to the same leading ids in both frozen sets; whether every token of the two tables is byte-identical could
not be checked on this box (no Qwen3.8 pack here).

## 3. Tests run (CPU only) and their results

The plan names one CPU test; it and the supporting checks, all under the setup's .venv
(/opt/llm/saguaro/.venv/bin/python - the system python3 lacks regex, which the tokenizer imports):

1. **build twice -> identical file (the plan's test).** `kl.py build --tokenizer scratch/qwen4-pack/tokenizer
   --out tools/qfn/kl-set-qwen4.json` then again to scratch/kl-set-qwen4-again.json: both sha256
   9006c31f...b9aa, `cmp` identical. The build's own split check passed for all six prompts (no windowed head part,
   windowed tail >= TAIL 1024); --short-read 1038. Log: scratch/build2.log.
2. **syntax**: ast.parse over tools/qfn/kl.py - OK.
3. **run path against the frozen set** (--dry-run, no engine): a Qwen4-shaped config (scratch/cfg-test.json:
   saguaro-qfn args --native/--pack/--expert-cache auto/--spec 3/--spec-min-p 0.5/--prefill auto/--max-context
   65536/--kv int8/--session-dir/--expert-profile/--expert-profile-save, gpu [1], env with SAGUARO_SM61_EXPERT_GRP=0)
   printed the expected engine line - --expert-profile-save dropped (DROP_VALUE), the FIXED args appended
   (--adapt-every 100000 --pcie-frac 0 --suffix-draft 0 --prompt-cache 6), --short-read 1038 from the set - and the
   env: CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=1, SAGUARO_LOGPOS / _TOPK=64 / _EXTRA=248046 (from the
   set's im_end) / SAGUARO_DUMP_FIRST_LOGITS, the config's env merged, FIXED_ENV's two keys. No engine spawned.
4. **tokenizer round trip**: §2 step 3, 0 failures; plus the qwen4-vs-qwen35 comparison above.

No other test modules: the plan names none, and none were run. (serve/test_qwen4_segments.py and friends stay skipped
on this box - no pack tokenizer installed here; they are unaffected by this change.)

## 4. The manager's commands on Paul - the SAGUARO_SM61_EXPERT_GRP KL gate

Context: the switch's kernel is NOT in this tree - it lives on branch saguaro/q1-port-sm61-expert-grp-v2
(engines/qfn/src/kernels/cuda/sm61_expert_grp.cuh, cc 6.1-gated, default off, not-token-identical by design - the
KL gate is its accuracy test; the branch's own REPORT §5 carries the compile / parity / load-matrix items). The gate
is a clean A/B on ONE binary - the port build - the switch off vs on, on Paul's P40 at gpu [1] (GPU 0 is production,
never touched; Paul's card protocol per bench/card-138/run_batch.py's header: claim the card, SIGTERM only the
llm-owned serve/server.py once its log shows no request for 5 min, never llama-swap's unload API there).

The set is committed - do NOT rebuild it on Paul (the frozen ids are the point; a rebuild needs the pack's tokenizer
dir and would differ after any source edit). Run from a checkout carrying this commit (the set and kl.py together).
The two configs: copies of the Qwen4 test config with "gpu": [1] and the env key set - and the test copy's
--session-dir and --expert-profile-save must point OUTSIDE the install (tools/card_tests/cardrun.py's test_config
does this; the 12-02 sweep filled an install with 189 GB of session folders).

```sh
# Paul, from the checkout's root. PY: the install's .venv python (compare needs numpy; run needs only stdlib).
PY=<install>/.venv/bin/python
CFG=<the Qwen4 test config, its "exe" the port-sm61-expert-grp-v2 build's saguaro-qfn>
OUT=<a folder outside the install, e.g. /data/llm/kl-sm61-expert-grp-12-15>
mkdir -p "$OUT"

# the two configs (the same copy run_batch.py's run_kl does, by hand):
$PY - "$CFG" "$OUT" <<'EOF'
import json, pathlib, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
cfg["gpu"] = [1]
env = dict(cfg.get("env") or {})
out = pathlib.Path(sys.argv[2])
for arm, v in (("off", "0"), ("on", "1")):
    c = dict(cfg, env=dict(env, SAGUARO_SM61_EXPERT_GRP=v))
    (out / f"cfg-{arm}.json").write_text(json.dumps(c, indent=1))
EOF

# the two runs (one engine load per arm: the model load, then the six prompts each read once, ~1030 scored
# positions apiece; every prompt's scored count is checked against the set - a split mismatch fails the run loudly):
$PY tools/qfn/kl.py run --config "$OUT/cfg-off.json" --set tools/qfn/kl-set-qwen4.json --out "$OUT/base"
$PY tools/qfn/kl.py run --config "$OUT/cfg-on.json"  --set tools/qfn/kl-set-qwen4.json --out "$OUT/on"

# the table + the verdicts (KL = KL(base || run) over base's top-64 per scored position; the pass rule prints with it):
$PY tools/qfn/kl.py compare "$OUT/base" "$OUT/on" --json "$OUT/kl.json"
```

While they run / after:

- The ON arm's engine.log must carry the kernel's start-up line - "saguaro sm61-expert-grp: Qwen4
  Q4_K/Q5_K/Q6_K/Q8_0 expert products on the grouped dp4a kernel where the sm_61 and shape guards allow
  (SAGUARO_SM61_EXPERT_GRP=1)" (sm61_expert_grp.cuh:183 on the port branch) - and the OFF arm's must not. The kernel
  takes only Qwen4's geometry (n_embd 2048 / n_ff 512) and declines a misaligned down_off at launch (the fall-through
  is the current kernel's); the P40 is cc 6.1, so the gate is live there.
- PASS rule (kl.py's RULE, printed by compare): mean KL < 0.01, top-1 >= 98%, confident top-1 (where base's top-2
  gap >= 0.5 nats) >= 99.5%, PPL <= base + 0.5%, mean first-token full-vocab KL < 0.01. A MARGINAL is overall top-1
  missed alone with a small KL and no confident flip. The port branch's REVIEW left the Q8_0 instantiation's
  shared-memory occupancy (~37 KB -> one block per SM) for the card to measure - the runs' per-prompt seconds in
  meta.json are for the manager's speed table, not part of the gate.
- If the manager wants the gate inside the card batch instead: bench/card-138/ports.py carries no row for this switch
  yet; run_batch.py --kl prints/runs exactly these kl.py lines for a row's switch (arms.kl_commands). Adding a row
  (switch SAGUARO_SM61_EXPERT_GRP, on "1", off "0" explicit - the baseline writes explicit off values, exact False,
  hosts ("p40",)) is the batch's way; this plan asked for the direct commands above.

## 5. GPU tests owed to the manager

- §4's two kl.py runs + compare on Paul's P40 (gpu [1]) - the SAGUARO_SM61_EXPERT_GRP accuracy gate (nothing in this
  change touches a GPU: the set is ids, the runs are the manager's).
- The port branch's own owed list stands beside it (the sm_61 nvcc compile, the HIP compile, sm61_expert_grp_parity
  both arms on the card, the full build, the REPORT §5 load matrix) - not duplicated here.

## 6. Open questions

1. **yaml-config's head is 8454, not 12000** - the repo's YAML (the four CI workflows, ~9.5K tokens) is shorter than
   the mangonel llama-swap yaml the old set used. The shrink rule handled it and the split check passes; if the lead
   wants the old 12K head, a larger YAML source has to join the repo (or the prompt re-pointed at another structured
   file - configs/*.json are only ~3 KB together).
2. **The agent transcript is self-referential** (it reads tools/qfn/kl.py's own lines 1-260; its scored tail is
   kl.py 260-380). Rebuilding the set after a kl.py edit changes the agent-tools prompt - the frozen JSON is the pin,
   rebuilds are deliberate acts (the original design had the same property with quant_quality.py; code-cpp/code-py
   embed generate.cpp / serve/server.py the same way).
3. **The Qwen3.8 set is untouched and would NOT rebuild identically**: its sources are the mangonel paths, gone from
   the tool. The frozen tools/qfn/kl-set.json stays as committed for the Qwen3.8 gates; a future Qwen3.8 rebuild would
   produce a different set (different sources) and should be committed as its own frozen file, as this one is.
4. **The port branch is unmerged** (saguaro/q1-port-sm61-expert-grp-v2): the gate's on-arm needs its build, and its
   REVIEW's MEDIUM-1 (the plan's UPDATE / UPDATE 2 items carried nowhere) is the manager's scope decision there.
5. **Whether the Qwen3.8 and Qwen4 tokenizer tables are byte-identical** could not be checked on this box (no
   Qwen3.8 pack here); the sizes match (248320 / 247587), the special ids match, and the shared prompt heads encode
   identically in both frozen sets. If they are not, nothing in this change depends on it - each set is built from
   its own model's pack tokenizer.