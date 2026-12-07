# REVIEW-RESULT — arch14-ondisk-formats

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (2 commits, 2 files, +367 lines, both docs)
against PLAN-arch14-ondisk-formats.md and REPORT-arch14-ondisk-formats.md. The deliverable is the inventory
`docs/design/arch14/ondisk-formats.md` (260 lines); the report matches what the commits contain. I re-verified
roughly 120 of the doc's `file:line` citations against this checkout (every §1–§8 row's load-bearing ones, all of
§7/§8's claims, all shipped-file sizes and absences). The doc is accurate and complete against the plan; the
findings below are one broken citation, one self-contradictory superlative, and a few filename nits. Nothing here
touches code behaviour.

## What the diff is (and is not)

- `b89045d78` — `docs/design/arch14/ondisk-formats.md` (new, 260 lines): the inventory, eight sections of
  `file:line` tables plus a verdict (§8) and open questions (§9).
- `a591df337` — `REPORT-arch14-ondisk-formats.md` (new, 107 lines).
- No other file. No code, no build files, no configs, no generated files. `serve/qfn_engine.py` untouched (and so
  `engines/qfn/serve/server.py` + the generator: not implicated). Base `ec20e9978` ("Merge Saguaro 1.3.4 back into
  dev") is an ancestor of HEAD ✓. `docs/design/arch14/` did not exist at the base ✓ (report's claim).

## Brief checklist

- **Correctness bugs**: none in code (docs only). Doc-content findings below.
- **Feature OFF → unchanged behaviour**: trivially satisfied — the diff changes no code path.
- **Locks / threads / stdout interleaving**: N/A — no code.
- **Generated file (`serve/qfn_engine.py`) only via source + generator**: unchanged ✓.
- **Tests that exercise the change**: the plan names no test modules ("No code changes, no builds, no GPU runs"),
  so there is nothing to exercise; the report correctly runs none. I ran no tests and no builds either.
- **Paths outside the repo / secrets**: the doc cites only in-repo paths. One nit: the report's compliance note
  (REPORT:100) quotes an absolute path to the shared git dir's `info/exclude` — a citation, not an access, but see
  finding 8. No secrets anywhere in the diff.
- **House style**: matches `handshake.md` @ `465a452fc` (same intro block, same table columns, `file:line`
  convention) ✓. Cross-references resolve: `SUMMARY.md` @ `597238059` (OQ-0 / A4 — this doc is the missing ninth
  inventory) ✓; `legacy-names.md` @ `5c3e80be3` §7.1–7.9, including the cited 7.4/7.6/7.8 ✓.
- **Commits**: two, named paths, no `Co-Authored-By`/`Claude-Session`/`Assisted-by` lines ✓. `PLAN-...md` left
  uncommitted and ignored (info/exclude:666) ✓, as the report says.

## Findings — minor

1. **Broken citation** — `docs/design/arch14/ondisk-formats.md:96` (§3, QFN identity row): cites
   `src/program/generate.cpp:11637-11674` for "the identity's config digest includes `engine` … and every resolved
   input (CLI, pack files, MTP)". `src/program/generate.cpp` has only 6,087 lines (`wc -l`); the cited content is
   in **`engines/qfn/src/program/generate.cpp:11637-11674`** (the `session_identity` lambda resolving CLI inputs,
   pack files and MTP; `session_config_fingerprint` called at :11702). The line range matches exactly, so the
   `engines/qfn/` prefix is simply missing. (The same row's other citation,
   `engines/qfn/src/core/conversation_file.cpp:960`, is correct.)

2. **Self-contradictory superlative** — `docs/design/arch14/ondisk-formats.md:93` (§3) calls `session_log.cpp:441`
   "the only place a version *number* is checked on read", and :188 (§7) repeats "the only numeric version check in
   the repo's state files". The doc's own tables list numeric version checks elsewhere: STRP `version != 1` refused
   (`engines/qfn/src/core/expert_cache.cpp:97-101`, cited at :66 and :201), LRP2 `ver != kRestoreFormatVersion`
   refused (`src/ling/ling_restore.hpp:474-478`, cited at :119 and :191), strata-pack `format_version` "checked on
   read" (:202), and GGUF v3 (`tools/gguf_reader.py:93-94`). The claim should be scoped (e.g. "the only numeric
   version check on *session* files") or dropped; as written it contradicts §2/§3/§7 of the same doc.

## Findings — nits

3. `docs/design/arch14/ondisk-formats.md:177` (§6): `tools/ds4/download{,_3.5bpw,_gguf,_ernie55}.json` — the real
   file is `tools/ds4/download-3.5bpw.json` (hyphen); the brace expansion implies a non-existent
   `download_3.5bpw.json`.

4. `docs/design/arch14/ondisk-formats.md:59` (§1, repeated :178): recipes "(maya-s/m/l, s24, s-v1)" —
   `tools/maya_quant/recipes/` holds `maya-l.json`, `maya-m.json`, `maya-s24.json`, `maya-s-v1.json`,
   `maya-s-v2.json`: there is no plain `maya-s`, and `maya-s-v2` is missing from the list.

5. `docs/design/arch14/ondisk-formats.md:78` (§2, GLM usage row): cites `src/core/glm_fast_path.cu:4758-4762`,
   which establish only the `SAGUARO_GLM_USAGE` opt-in; the `expert_usage.txt` name and the "layer e:count" format
   are at `src/core/glm_fast_state.hpp:781`, `tools/make_profile.py:29` and `tools/glm_tier_replay.py:55`. The
   claim is right; the citation covers half of it.

6. `docs/design/arch14/ondisk-formats.md:34` (§1): "tools/gguf_reader.py:17,90" — line 90 is the magic check; the
   version-3 check/raise is at :92-94, so the "version 3" half of the claim is not on the cited line.

7. `docs/design/arch14/ondisk-formats.md:85` (§3 intro): "All six engines keep conversations on disk" — the
   section's table covers **seven** engines (QFN plus the six line engines), and LING's state is restore points
   (LRP2), not conversations. The count is ambiguous at best.

8. `REPORT-arch14-ondisk-formats.md:100`: claims this report "is named by the shared `info/exclude` (line 667 …),
   so it is committed with `git add -f`". `git check-ignore -v REPORT-arch14-ondisk-formats.md` currently matches
   **nothing** (rc=1); the only nearby entry is `PLAN-arch14-ondisk-formats.md` at line 666 (and `REVIEW-RESULT.md`
   itself at line 42). Either the exclude entry changed after the report was written or the claim was stale — the
   `-f` was not needed for this file as the tree stands. (The note also quotes a path outside the worktree —
   harmless, but the worktree's git dir is shared with `/data/llm/maya`.)

## What I verified as correct (spot-check pass, all resolved in this checkout)

- **Magics/constants**: GGUF v3 (`tools/gguf_reader.py:17`), strata-pack `format_version: 1`
  (`tools/strata_pack.py:42,215`), `.strata` header/sniff (`src/strata_fmt/strata_pack.hpp:3-4,50`;
  `tools/strata/strata_pack.py:16`), `native_experts.txt` v3/v4 comment (`tools/iq_pack.py:280,447`), STRP v1
  (`tools/make_profile.py:44`; read/write gates `engines/qfn/src/core/expert_cache.cpp:89-101,173+`,
  `src/core/expert_cache.cpp:32-34,144`), STRSESS v1/v2 (`engines/qfn/src/core/conversation_file.cpp:47-52`),
  session-log v3 refused on mismatch (`engines/qfn/src/core/session_log.cpp:63,441`), `.sessionlog` ext
  (`engines/qfn/include/strata/core/session_log.hpp:20`), MAYALST2/GMAYESS1 (`src/core/glm_fast_path.cu:9914,1498`
  of `src/program/generate.cpp`), DS4SLOT2/DS4META3 (`src/ds4/ds4_model.cu:12128`, `src/ds4/ds4_main.cpp:1030`),
  MM3STAT1/MM3DSPK1 (`src/mm3/mm3_meta.hpp:22`, `src/mm3/mm3_state_gate.hpp:73`), HY4CONV2 with conv1 dropped
  (`src/hy4/hy4_conv.hpp:27-31`), HY4STAT1 (`src/hy4/hy4_main.cpp:810`), IK2CONV1 (`src/ik2/ik2_convs.hpp:43`),
  IK2HOT1 (`src/ik2/ik2_main.cu:11226`, within the cited 11220-11230), HY4HOT1 (`src/hy4/hy4_model.cu:8321-8334`),
  LRP2 v2 + `maya-ling-v2` (`src/ling/ling_restore.hpp:26-27,176-180,474-478`), LNGP (`src/ling/ling_sys.hpp:527`),
  MMI1 (`serve/mm3_vision.py:9,179`; `src/mm3/mm3_main.cpp:120`; `src/hy4/hy4_main.cpp:517`),
  STRATA_GEMM_AUTOTUNE_V1 (`engines/qfn/include/strata/prefill/gemm_autotune.hpp:13,79`), and the two hipBLASLt
  magics (`engines/qfn/strata_control/hipblaslt_tuning.py:39` vs `src/prefill/hipblaslt_tuning.hpp:47` — the doc's
  "two magics for one format" claim is real).
- **§8.1 headline (raw profiles)**: DS4 `save_profile` writes bare `uint32` counts via `fwrite`, no header
  (`src/ds4/ds4_model.cu:27166-27196`); MM3 same shape (`src/mm3/mm3_model.hpp:41,247-248`); IK2
  `int32 n_layer, int32 E, uint64 counts` (`src/ik2/ik2_main.cu:414-415`). The "worst failure mode" framing is
  supported.
- **Migrations (§7)**: savings `migrate()` + `*.migrated` (`serve/savings.py:48-70,531-547`), IK2 calib dual-read
  `~/.saguaro/` → `~/.maya/` (`src/ik2/ik2_main.cu:6982-7001`), config/note name dual-read
  (`tools/config_names.py:24-25,83-85`), env rename `MAYA_`/`STRATA_` → `SAGUARO_` with MAYA winning
  (`tools/saguaro/migrate_configs.py:28,44-54`), DS4 shared-slot pop (`saguaro.py:8739-8747`), build-stamp/config
  renames (`saguaro.py:1354-1381`), lt-picks copy into `var/` (`serve/server.py:3553-3560`), `take_learned`
  (`saguaro.py:5432-5435`).
- **Shipped data**: all seven profile sizes match `ls -la data/*.bin` (ds4 61,440 = 15,360 u32; glm 106,008; qfn
  196,632; mm3 30,720; ik2mini 24,584; ik2small 147,464; ling32 83,984); HY4 hot seeds S/M/L/XS + README present;
  `data/expert-profile-qwen4.bin` is indeed referenced (`saguaro.py:789`) but untracked — the doc's OQ-1 stands;
  catalogs, fixtures, `tools/hip/*.txt` (gfx1100/gfx1151, `-glm-` and plain, per-version), `tools/goldens/`,
  `serve/testdata/`, `serve/fixtures/`, `tools/saguaro/fixtures/`, `bench/results/`, `bench/hy4/results-*.jsonl`
  all exist as listed.
- **Absence claims (§5 last row)**: `serve/response_store.py`, `serve/engine_stats.py`, `serve/telemetry.py` exist
  but write nothing to disk (response_store: no file writes; engine_stats: reads the engine log `rb`; telemetry:
  reads sysfs, writes stdout) — the doc's "nothing on disk" is correct.
- **Pack math**: `tools/pack_layer.py:4-8`'s layout sums to exactly 1,382,400 B (819,200 + 409,600 + 102,400 +
  51,200) ✓; `tools/exl3_pack.py:550` hand-writes the `<IIQQ` GGUF header ✓.
- **saguaro.py citations**: 129/132/803 (build stamps), 748/788/789/843/860/939 (profiles), 826 (HY4_PACK_FILES),
  4733/4736-4740 (sources.json/pack_stale), 5340-5343/5432-5435/5666 (learned profile), 5482 (GLM slot keep),
  9655/10563/10619/11253/12397/13012 (slot dirs), 10295 (MOVED.txt), 10298-10333 (kept_conversations/install
  state), 12997/13564 (IK2 WARM / LING profile) — all resolve as described.
- **serve/qfn_engine.py:245-253**: the stale `*.tmp` sweep with the /proc scan is there ✓ (doc only reads it).

## Tests run and GPU tests left to the manager

- **Tests run: none.** The plan names no test modules and forbids builds/GPU runs; the diff is two markdown files,
  so there is nothing to exercise. Verification was citation-level (grep/sed/`git show`/`git check-ignore`), all
  inside the worktree.
- **GPU tests left to the manager: none.** Nothing was built or run — no engine, no CUDA/HIP binary, no
  `nvidia-smi`. (Same note as the report: the 1.4 work this inventory feeds will need real-hardware verification
  when implemented.)

## Compliance notes for this review

- Stayed inside the worktree; relative paths only; no `cd ..`, no `git stash`, no sub-agents.
- No GPU command of any kind; no builds.
- Only `REVIEW-RESULT.md` written; nothing else edited or committed. (The file is covered by the shared
  `info/exclude` at line 42, so committing it follows the house `git add -f` pattern.)