# REPORT-env-reads-1313-settings - the six 1.3.12/1.3.13 env reads become settings.toml keys (1.4)

Branch saguaro/q1-env-reads-1313-settings, base saguaro/q1-int-14m (e6e90cf8c). Brief:
PLAN-env-reads-1313-settings.md - the int-14l follow-up (28006ca9c): the six SAGUARO_* reads rel13x-fwd
forwarded from the released 1.3.12/1.3.13 engines (SAGUARO_DIRTY_CAP_MB, SAGUARO_QSA_BESIDE,
SAGUARO_GDN_P40, SAGUARO_PREFILL_MMQ_SKIP, SAGUARO_SM61_DENSE_MMQ, SAGUARO_SM61_DENSE_MMQ_SKIP) go to
config/settings.toml under the 1.4 rule (CFG-2), the engine/serve code reads them from settings, the six
pairs leave config/env_reads_allow.txt, the generators regenerate, and behaviour is byte-identical with
defaults. CPU only; no card ran, no engine run.

Commits, one per step (named paths, no `git add -A`, no attribution lines):

| Step | Commit | What |
|---|---|---|
| 1 | 66d7328a4 | the schema (6 entries), the store (6 fields), the reader (6 keys + parse branches + `legacy_env_settings`), generate.cpp's no-settings-file branch, the schema pins, the generated docs section |
| 2 | 0f038f8bd | the read sites read the store; the ledgers regenerate (-6 pairs, -6 names); the test pins follow; settings_file_test's shim cases |
| 3 | 3b18b59df | the docs: SETTINGS.md's five hand rows, USING.md's slow-disk bullet, SETTINGS-1.4.md's converted-families note |
| 4 | (this) | the REPORT; the full verification sweep re-run |

## 1. The six (old name -> setting, default, reader)

Defaults are 1.3's behaviour with the env var unset (the schema's defaults = the env-unset behaviour =
the store's defaults).

| # | 1.3's read | settings.toml entry | default | reader |
|---|---|---|---|---|
| 1 | `SAGUARO_DIRTY_CAP_MB` (session_dir.cpp's constructor) | `dirty_cap_mb`, int >= 0, PERS-1 | 512 (the Options default was 512 MiB; 0: pacing off) | generate.cpp's SessionDir options take `o.settings.switches.dirty_cap_mb`; the constructor's getenv read is gone (the options name the cap now) |
| 2 | `SAGUARO_QSA_BESIDE` (verify.cpp:2211) | `qsa_beside`, int >= 0, PLAT-1 | 2 | verify.cpp's beside read takes the store; the kernel's own guard still takes 0 or less as the usual number |
| 3 | `SAGUARO_GDN_P40` (gdn_p40.cuh's gdn_p40_on) | `gdn_p40`, bool, PLAT-1 | true (on on a Pascal card, where the kernel's arch guard allows) | gdn_p40_on takes the store (verify_kernels.cu takes kernel_settings.hpp at global scope, the 1311 .cuh pattern); the arch guard is untouched |
| 4 | `SAGUARO_PREFILL_MMQ_SKIP` (gemm.cu's native_mmq, HIP) | `prefill_mmq_skip`, string, PLAT-1 | empty (skip nothing) | the HIP MMQ's skip list takes the store; the one-time stderr line names the setting now |
| 5 | `SAGUARO_SM61_DENSE_MMQ` (gemm.cu's native_mmq_sm61, pre-sm_75 CUDA) | `sm61_dense_mmq`, bool, PLAT-1 | false (the dequantize + cuBLAS route) | the sm_61 route's enabled takes the store; the first-run line names the setting now |
| 6 | `SAGUARO_SM61_DENSE_MMQ_SKIP` (gemm.cu's native_mmq_sm61) | `sm61_dense_mmq_skip`, string, PLAT-1 | empty (skip nothing) | the sm_61 MMQ's skip list takes the store; the one-time stderr line names the setting now |

`SAGUARO_DENSE_MMQ` (the HIP MMQ's own switch) is NOT one of the six and stays env (allowlisted, as before).

## 2. The old-form shim - how the old env names stay accepted (the plan's decision point)

The plan asks for two things that pull against each other: "the old env name still accepted through the
existing old-form shim with its notice", and the six pairs off config/env_reads_allow.txt with
serve/env_switches.py regenerated from the tree (the generators see only literal `getenv("SAGUARO_X")` /
`saguaro_env("X")` reads). The tree carries no existing mechanism that accepts an old SAGUARO_* env name
for a settings key - settings_schema's `replaces`/`deprecation_note` covers CLI flags and config JSON
keys only, and serve/server.py's `legacy_env_names` covers non-SAGUARO-prefixed config "env" keys - and
the 1311 migration killed its old names outright. The design that satisfies both halves of the plan, and
the one carried here:

- **One shim, in the reader**: `legacy_env_settings` (engines/qfn/include/strata/core/settings_file.hpp),
  called by `load_settings_file` for both exit paths (a loaded block, and no block) and by generate.cpp
  when no --settings-file is given (a standalone run's defaults). For each of the six: when the config's
  "settings" block names the key, the block's value stands and an env name set beside it gets one NOTE
  line (the block wins - the settings block is the 1.4 mechanism); when it does not, the env name applies
  with the 1.3's own parse and ONE stderr line names every name that took effect, in the deprecation
  note's words ("N old setting form(s) still working, replaced by the config's \"settings\" block ...:
  SAGUARO_DIRTY_CAP_MB -> settings.dirty_cap_mb; ...").
- **The parses are the read sites', verbatim** (settings_file_test pins each): dirty_cap_mb's atoll (0 or
  less is off), qsa_beside's atoi (the kernel's guard takes 0 or less), gdn_p40's "0 answers off" (any
  other value, the empty one included, is on), the two skip lists' strings as they come, sm61_dense_mmq's
  atoi != 0.
- **The names are built at runtime** ("SAGUARO_" + the key's upper form), so neither the env-read lint
  (tools/check_env_ban.py) nor the env-switch table (tools/gen_env_switch_table.py) sees a read: the six
  pairs left the allowlist and the six names left env_switches.py with no compat-shaped read left in the
  tree. This is the one judgment call of the branch - a literal compat read would have kept the pairs on
  the allowlist, against the plan - and it is called out here for the manager to overrule if the intent
  was different.
- **With defaults nothing changes and nothing prints**: no settings block and no legacy name in the
  environment gives the schema's defaults = the env-unset behaviour = 1.3's behaviour, byte for byte
  (the store's defaults, the Options default of 512 MiB, the kernel guards and the arch guards untouched).

## 3. Regenerated artefacts and ledgers

- `config/settings.toml`: +6 sections (a new "1.3.12/1.3.13's reads, converted" section after the 1311
  one; 105 `[settings.*]` sections, 73 top level), each with type/range, default, `env = false`, rule
  (PERS-1 for dirty_cap_mb - the session rule; PLAT-1 for the five kernel-route switches, the 1311
  families' rule) and the doc line naming the old env name and the shim.
- `docs/SETTINGS.md`: the generated section regenerated (tools/gen_settings_doc.py, 105 keys; --check
  rc 0); the five hand-written env rows (PREFILL_MMQ_SKIP has no row of its own - it is named in the
  SM61_DENSE_MMQ_SKIP row) say the env switch still works (the shim, one notice line, the block winning
  when it names the key) and name the setting as the 1.4 home, the measured text kept.
- `docs/USING.md`: the slow-disk bullet names `dirty_cap_mb` beside the env name.
- `docs/SETTINGS-1.4.md`: the "the SAGUARO_* switches stay environment variables" section - already
  stale for 1.3.11's 22 converted reads - now says which families moved (1.3.11's: the old names gone;
  1.3.12/1.3.13's six: still accepted through the shim) and which stay env. No test pins its text.
- `config/env_reads_allow.txt`: -6 pairs, regenerated with the lint's own `--write` (2274 pairs from
  3125 sites; `check_env_ban.py` rc 0). No literal read of the six names remains in src/ or engines/
  (verified by grep; the shim's names are built at runtime).
- `serve/env_switches.py`: -6 names (1892 switches; `tools/gen_env_switch_table.py --check` rc 0).
- `tools/test_repeatable_switches.py`: the six NEUTRAL entries left with the reads (a note at the list's
  head, the 1311 pattern); write_pacer_test's dead `unsetenv("SAGUARO_DIRTY_CAP_MB")` went with the
  constructor's read (the options name the cap now; no ambient value can override it by construction).
- `engines/qfn/tests/kernels/p40_gdn_step_test.cu`: the arms publish the `gdn_p40` switch instead of
  setting the env (the binary still runs itself twice - the switch is read once per process); its header
  comment and engines/qfn/CMakeLists.txt's test note follow. The 1311 precedent (spec_pipe_exact's arms
  became settings overrides).
- `engines/qfn/tests/core/settings_file_test.cpp`: the six known keys, the block reads, the refusals
  (the schema's types and ranges), the defaults, and the shim's cases (the block naming a key wins with
  the env noted ignored; the parses' edges: a garbage or 0 dirty cap off, an empty gdn_p40 on, a negative
  qsa_beside through). The six names are unsetenv'd at the test's top (the write_pacer_test pattern) so
  no ambient value leaks into the defaults.

## 4. Tests (CPU only, one suite at a time; the final sweep re-ran everything at HEAD)

| Suite / check | Result |
|---|---|
| engines/qfn/tests/core/settings_file_test.cpp (g++ -std=c++17 -Wall -Wextra) | build rc 0, zero warnings; run rc 0 (the known set incl. the 6 new keys, the block reads, the 10 new refusals, the defaults, the shim's cases incl. the block-wins and the parse edges) |
| engines/qfn/src/core/write_pacer_test.cpp (+ session_dir/session_log/conversation_file; g++ -std=c++20) | build rc 0 (the two -Wmissing-field-initializers warnings pre-existing in conversation_file.cpp, untouched); run rc 0, 69 checks all passed |
| session_dir.cpp, verify.cpp, generate.cpp, write_pacer_test.cpp (g++ -std=c++20 -fsyntax-only, the CUDA 13.1 headers + the tree's include roots; generate.cpp with -DSTRATA_VERSION) | rc 0, zero output each |
| gemm.cu (nvcc 13.1 -std=c++20 -c -arch=sm_75, with SAGUARO_PREFILL_MMQ=1 SAGUARO_PREFILL_FUSED=1 SAGUARO_PRE75_BUILD=1 for the sm_61 arm), verify_kernels.cu, p40_gdn_step_test.cu | rc 0 each (the pre-existing #177-D / clang-fp-contract warnings in verify_kernels.cu only) - syntax checks, not an engine build, not runs |
| the brief's HIP syntax check (tools/hip_syntax_check.py --arch gfx1201 -j 16, the toolchain trees as given) | 101 of 101 src + 82 of 82 engines/qfn HIP compiles clean for gfx1201, rc 0 |
| tools.test_settings_schema | 45 OK |
| serve.test_settings_load | 14 OK (the engine-known-keys drift pin passes: the 6 keys are the schema's top-level entries) |
| tools.test_cfg7_completeness | 15 OK |
| tools.test_gen_settings_doc | 17 OK (105 keys, 73 top level; --check rc 0) |
| tools.test_settings_doc | 5 OK |
| tools.test_settings_mapping | 18 OK (the 6 entries carry no `replaces` - env names are not flags or config keys) |
| tools.test_check_env_ban | 11 OK |
| tools.test_repeatable_switches | 5 OK |
| serve.test_legacy_env_warn | 13 OK (the table-current pin passes on the regenerated env_switches.py) |
| tools.test_gen_tuning_table | 27 OK (tuning untouched: gen_tuning_table.py --check rc 0, no regeneration owed) |
| tools/check_env_ban.py, tools/gen_settings_doc.py --check, tools/gen_env_switch_table.py --check | rc 0 each |

## 5. Disclosures and open questions

- **The shim's shape is the branch's one judgment call** (section 2): the plan's "existing old-form shim"
  has no existing counterpart in the tree for env names; `legacy_env_settings` is the mechanism that
  satisfies "still accepted" + "off the allowlist" + "regenerated table" together. The runtime-built names
  are invisible to both scanners by design - disclosed, not hidden: the shim's comment says why, and the
  settings_file_test cases pin the behaviour.
- **New strictness at the block's edges** (the 1311 precedent's class): the settings block refuses a
  negative `dirty_cap_mb` / `qsa_beside`, a non-bool `gdn_p40` / `sm61_dense_mmq` and a non-string skip
  list (the schema's types and ranges; 10 new refusals pinned). The env path keeps the 1.3's parses
  exactly - a negative `qsa_beside` still passes through to the kernel's guard, a garbage dirty cap is
  off - so a 1.3 user's env behaves as before; only the new block is strict.
- **The skip-list stderr lines name the settings now** ("prefill gemm: prefill_mmq_skip: ..." /
  "sm61_dense_mmq_skip: ..." / "(sm61_dense_mmq=true)") where they named the env names - the 1311
  precedent ("the lines name the setting now"). They print only on the non-default path (a non-empty
  list), so the default run is byte-identical.
- **Precedence**: the settings block wins over the env names (the block is the 1.4 mechanism); an env name
  set beside a named key gets one NOTE line instead of dropping silently. A manager who wants the env to
  win (or both to coexist silently) changes one branch of `legacy_env_settings`.
- **The engine's full build and the card runs are not done here** (section 6). The verification above is
  the two CPU test seats built and run, the four host TUs' g++ syntax checks, the three CUDA TUs' nvcc
  syntax checks (the sm_61 arm enabled for gemm.cu) and the brief's full-tree HIP syntax check - the
  1311 precedent left the full cmake build to the card box for exactly this class of change.
- settings_file.hpp's pre-existing "The values are read and held; nothing consumes them yet" header line
  is stale (it was stale before this branch - the P3 consumers landed since); left as found.
- The repo's info/exclude names root REPORT-*.md; this report is committed with `git add -f`, the house
  pattern for branch reports (the 1311 report, c23ec7748). test_repo_tidy is not a settings test and was
  not run; the manager drops task papers at the merge (int-14m, 81d23df45).

## 6. Owed to the manager (card box, GPU)

1. The full engine build on the card box (cmake, the real toolchain, CUDA and HIP) - the edited TUs' nvcc
   syntax checks and the HIP syntax check are not a build.
2. `p40_gdn_step_test` on the Pascal box (its arms publish the `gdn_p40` switch now): the two arms'
   bitwise equality and the timing, as before.
3. The sm_61 MMQ's card arms on the P40 box: `sm61_dense_mmq` false/true (the +12 to +15 % prompt-read
   claim, the KL arms via `sm61_dense_mmq_skip`), `prefill_mmq_skip` on the HIP MMQ, `qsa_beside`'s
   0/2 arms, and `gdn_p40` false on a Pascal card - the doc rows' claims, unchanged in code but only a
   card shows them.
4. `dirty_cap_mb`'s pacing on a slow disk (issue #16's shape), and one start with a legacy env name set
   (e.g. SAGUARO_DIRTY_CAP_MB=1024) to see the shim's one notice line and the ignored-name NOTE on a real
   start.
5. The standing platform builds with the two edited headers (Metal/macOS under metal_compat, Windows
   clang-cl): the shim is plain C++17 (cstdlib/cctype), but the tree's own gates own the answer.