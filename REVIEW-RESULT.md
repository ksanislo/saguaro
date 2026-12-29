# REVIEW-RESULT-docs-host-check-144: what a user reads about 1.4.4 is what 1.4.4 does

MERGE-WITH-NITS

Reviewed `git diff 50c222fd6d45bf343fea093ddada68ca66f6e48e..HEAD` (aeaeeae56e the five doc files +26/-8,
6f69d64bac the report) against PLAN-docs-host-check-144.md and REPORT-docs-host-check-144.md. The diff is
markdown only - no code, no generated file (serve/qfn_engine.py untouched), no paths outside the repo, no secrets,
no test changed, no assertion weakened. I re-ran the report's key computations myself with the venv python
(read-only, CPU only) and re-checked its citations at HEAD; every one I tested reproduced (details under
Independent verification). One citation nit in the report (N-1); nothing in the committed docs is wrong.

## Plan conformance

| # | PLAN item (binding) | Status |
| --- | --- | --- |
| 1 | Read as a user: README.md, docs/SETTINGS.md, docs/models/{inkling*,ling*,qwen4*}.md, docs/SPEEDS.md, the 1.4.4 section of CHANGELOG.md | done - REPORT's fixes 1-6 and V-1..V-6 cover every file on the list (README and SPEEDS read, verified true, untouched; the diff touches the other five) |
| 2 | Check each statement on settings, defaults, file names, commands and limits against the code (saguaro.py, serve/, models/<fam>/*_spec.hpp) | done - REPORT's statement -> file:line records; independently re-verified below |
| 3 | Fix what is wrong | done - aeaeeae56e (five files, +26/-8) |
| 4 | List what you could not settle | done - REPORT U-1..U-5 (measurement/external-source claims no code settles; none contradicted) |
| 5 | No new claims on speed | done - the diff adds and alters no speed figure (verified cell by cell in the diff) |
| 6 | No texts of the setup's menu | done - the new SETTINGS.md section and the edited bullets quote no menu text |
| 7 | README without a mention of Maya | done - README untouched; `grep -c Maya README.md` = 0 |
| 8 | REPORT: statement -> file:line that proves or refutes it | done - 6f69d64bac |
| 9 | Docs only: no code, no build, no card | done - the diff is five markdown files; no build or card use owed |

No required item missing or deferred. D-069 checked: the diff adds no decision by a card's product name (the new
Inkling text says "on NVIDIA and on AMD" - backends, not cards; the T4/P40/9070 mentions are pre-existing
measurement labels). Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified).

## Independent verification (what I re-ran or re-read myself)

- Fix 1 (qwen4 page "layer 2" -> "layer 1"): `engines/qfn/include/saguaro_qfn/core/geometry.hpp:102-103`
  (`n_ple_layers = 1`, `ple_layer = 1`), the GGUF refusal at
  `engines/qfn/include/saguaro_qfn/core/family_layout.hpp:207-218`, `blk.1.ple_key.weight` /
  `blk.1.ple_value.weight` at `engines/qfn/src/core/native_dense.cpp:168,232,284,305`, the engine's own
  "WITHOUT IT LAYER 1's PLE IS SILENTLY SKIPPED" at `engines/qfn/src/program/load_helpers.cpp:646`,
  `docs/SETTINGS.md:2693` ("layer 1's lookup"), `tools/qwen4/make_synthetic.py:144` (`ple.layers=[1]`) and
  `tools/qwen4/test_qwen4_tools.py:46` (asserts `[1]`) - all as cited. The stale `tools/qwen4/models.json:56`
  `"ple_layer_ids": [2]` exists and, per the report's tree-wide grep claim, no code reads it; leaving tool data
  alone under a docs-only plan is right (REPORT O-1 stands).
- Fix 2 (citation repoint): `docs/MODELS.md` carries no "43.6" (grep); the figure is at `docs/SETUP.md:95` and
  `CHANGELOG.md:2257`; `abd81484bc` (2026-12-26) did move the facts out of MODELS.md, after `3e260e70bd` added the
  citation. The new `[SETUP.md](../SETUP.md)` link resolves.
- Fix 3 (Inkling 24 GB context): ran `families/ik2.py` - `layout([{'vram_gb': 24, 'arch': 60}])` -> context 262144,
  resident; `arch 75` -> 262144; `amd_layout({'vram_gb': 24, 'arch': 'gfx1100'})` -> 262144; 16 GB -> 32768
  (offload); `TWO_CONTEXT` 131072, `RECOMMEND_MAX` 262144 - every figure in the report's fix 3 reproduces. The
  elastic-start path the report describes is real (`families/ik2.py:168-173`, the committed-start return).
- Fix 4 (Ling 262K parallel = 3): ran `families/ling.py` - `max_parallel(v, 262144)` = 3 for v in 23.0..26.0;
  `max_parallel(24, 32768)` = 16; `max_parallel(8, 262144)` = 1; `max_parallel(8, 32768)` = 2;
  `conv_gib(262144)` = 2.323 - as the report says, 4 is unreachable at 24 GB-class.
- Fix 5 (Hy4/MiniMax bullets): `serve/families/hy4.py` refuses `--mtp`/`--dfly2`/`--draft-trial` (REFUSED,
  :62-64), `--drafting` on and `--draft` > 0 (:113-124), several cards (:126-127) and the K/V streaming flags
  (:57-61); serves pictures via the pack's tower (:13-15). `serve/families/mm3.py` refuses the drafters
  (REFUSED :49-51, `--dspark` on :117-122), tensor parallel and the measuring modes (REFUSED incl. `--tp`,
  `--profile-out`; pinned by `serve/test_mm3_host.py:123-124`). The new CHANGELOG bullets (:36-39) match the
  modules' own refusal lists. The C++ drafters being built-but-unreachable is as the report says
  (`docs/design/HY4-ON-HOST.md:158-160`, `docs/design/MM3-ON-HOST.md:3,82-85`).
- Fix 6 (the six `SAGUARO_*_HOST` rows): the switches exist and read config-then-shell
  (`serve/families/ik2.py:23,81`, `serve/families/ling.py:25,97`, the same shape in the other four);
  `HOST_DEFAULT`/`DEFAULT_HOST = False` in all six (`ik2.py:24`, `ling.py:26`, `ds4.py:23`, `glm.py:23`,
  `hy4.py`, `mm3.py:21-22`); Mac keeps the old engine (`ik2.py:100-101`, `host_port.py:156-157`); `=1` on a host
  without the family refuses with the way back (`host_port.py:170-177`, pinned by
  `serve/test_hy4_host.py:213-226`); the setup builds the host carrying Inkling 2 and Ling only
  (`saguaro.py:3353` `HOST_PAIRED = {IK2_TARGET, LING_TARGET}`). The new section at `docs/SETTINGS.md:2924-2940`
  states exactly this, satisfies ref/RULES.md:12, and adds no menu text.
- V-2's sampling claims: `runtime/serve/src/engine_server.cpp:65-79` (top_p default 1.0, min_p clamped 0..1,
  penalty_last_n clamped 0..4096) against `admission_parse.hpp:221,279,282-283` and
  `engines/qfn/src/program/generate.cpp:1085` (`kPenaltyWindowCap = 4096`), applied at `:17100`; the -1 -> 4096
  mapping at `serve/model_host.py:45-47,264-270`. All as cited.
- V-3: `saguaro.py:1539-1553` - the HIP `--gpus` parse admits a lone `0` ("as --gpu N does"), the comment matches.
- V-4's fit: ran `families/qwen4.py` - `fit("35b-a3b", "ud-iq2_xxs", [16.0], 64.0)` -> where "vram", "every expert
  in VRAM (11.1 GB in all); its 11 GB n-gram table in RAM"; `tools/qwen4/models.json` carries 717727840 (DMTP) and
  40960917696 (BF16 engram) as cited; `default_quant` ud-q4_k_xl at :389.
- Commit shape: `aeaeeae56e` is exactly the five named doc files, +26/-8, named-path add (no `-A`); the report
  commit `6f69d64bac` adds only REPORT-docs-host-check-144.md. No attribution lines in either. The diff touches no
  path outside the repo.

## Findings

### Nits (report text only; no doc or code change needed)

- N-1. REPORT fix 2 cites the CHANGELOG figure at `CHANGELOG.md:2256`; the "43.6 tokens/s" line is `CHANGELOG.md:2257`
  (the sentence spans 2256-2258). A one-line slip in a citation inside the report; the claim itself ("the figure
  lives on today in ... CHANGELOG.md") is true.
- N-2. REPORT fix 3 cites `families/ik2.py:417-420` for `big_context`; the `def` is at :418 (inside the cited
  range - cosmetic only).

No correctness bug, no behaviour change with any feature off (the diff is documentation), no lock/thread/stdout
concern (no code), no generated file touched, no test changed or weakened, no path outside the repo, no secret.

## GPU / build obligations

The branch touches no source file (five markdown files), so no CUDA build and no HIP syntax check is owed -
nothing was compiled, nothing on a card. No GPU test is owed to the manager: the plan is docs-only ("no code, no
build, no card") and the report's open questions (U-1..U-5) are measurement records the manager's existing test
logs settle, not new runs. The plan names no test module, so none was run here; my verification was read-only
computations against the tree's own `families/*.py` with the venv python, CPU only.

## Verdict

MERGE-WITH-NITS - the six fixes are each proved against the code at HEAD (I re-ran the computations and re-read
the citations independently), the plan's holds are honoured, and the only findings are two citation slips inside
the report itself (N-1, N-2). The report is committed (`6f69d64bac`); pushing is the manager's job.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified).