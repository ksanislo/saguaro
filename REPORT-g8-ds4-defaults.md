# REPORT-g8-ds4-defaults — DeepSeek: elastic conversations and slot keep on by default (Saguaro 1.2.5)

Branch `saguaro/q1-g8-ds4-defaults`, on the `saguaro/q1-ds4-elastic` base (500bcd90b). The audit rows this
task closes are ref/REPORT-a1-engine-parity.md §6: the **M** (`DS4_ELASTIC_CONV` opt-in) and the **S**
(`SAGUARO_DS4_SLOT_KEEP` opt-in). Two commits: `c099a8a6b` (engine), `6779dbdb9` (setup config + docs).
No server started, no GPU touched. Line numbers are the tree as committed.

## 1. Elastic conversations (audit M) - already on by default in the base; verified, not changed

`el_open()` (`src/ds4/ds4_model.cu:1758-1772`) with `DS4_ELASTIC_CONV` **said nothing**: on wherever a
conversation can still be backed past the pool - CUDA virtual memory, one-GPU GGUF MXFP4 layers
(`el_layers_ok` :1748-1755), and a lending expert tail the pool can draw granules from (the load says why
where it falls back to whole allocation); `=1` forces elastic, `=0` refuses it ("an explicit 0 turns them
off" holds). The allocation site takes the reservation path when the pool is open (`:10409`), the serve
loop grows and gives back without the env (`ds4_main.cpp:1943-2145, 2333-2751`). The config writer
deliberately writes **no** `DS4_ELASTIC_CONV` (see §2): unset is the on-where-supported default, and
forcing `=1` on a rig no card can lend bounds the pool and refuses long prompts instead of serving off
whole caches (base REPORT-ds4-elastic.md open question 1). Results unchanged: the same FP4 rows, only
*when* granules map (base report §2).

## 2. Slot keep across runs (audit S) - now on by default

* **Engine** (`src/ds4/ds4_main.cpp:853-854`): `SAGUARO_DS4_SLOT_KEEP` was `getenv() != nullptr && atoi != 0`
  (off unless said); it is now **on unless the env says 0** (`slot_keep_env == nullptr || atoi != 0`).
  Everything the switch gated follows `slot_max` (`:855`, `:1282` folder + start prune/load, `:1350` the
  SIGTERM/SIGINT/SIGPIPE `SIG_IGN` that keeps a QUIT-time slot write from being ended mid-write, `:1416`,
  `:3355`, `:3364`), so with it: a displaced conversation is set aside and taken back, the folder keeps
  slots across runs, and the engine's end writes the RAM slots out - on every serve run. Comments at
  `:13-16` and `:831-850` now say so. `SAGUARO_DS4_SLOT_KEEP=0` restores the old behavior exactly
  (no slots, no folder, no signal changes). Results unchanged: a restored read continues the exact kept
  state (docs/SETTINGS.md "conversations kept"); the visible change is reuse (`reused` on DONE, the
  `ds4 slots: saved/took back` lines, and the start's `NOTE sessions: folder ...` note - the server logs
  NOTE lines as `[saguaro] ...`, `serve/server.py:1786`).
* **Config writer** (`saguaro.py:7017-7026`, `write_config_ds4`): a DeepSeek setup now makes and names the
  model's `var/slots` as `SAGUARO_DS4_SLOT_DIR` (the QFN configs' `--session-dir` pattern, saguaro.py:8418)
  - `setdefault`, so a folder the config before names wins, and an `OSError` (unwritable) warns and leaves
  the engine's own `<pack>/slots` default in place. It writes **no** `SAGUARO_DS4_SLOT_KEEP`: the engine
  default now rules, and this keeps an explicit `0` - shell's or config's - working (a config `env` entry
  overrides the shell in the server's `child_env`, serve/server.py:3112, so writing `1` would have broken
  "an explicit 0 turns them off" for shell users).
* **Docs**: docs/SETTINGS.md (`:620`, `:1766-1768`, `:1772` keep now `on`, `:1777` the setup's folder),
  docs/MODELS.md `:118-123`, docs/DIVERGENCE.md `:153-160` (elastic: on by default since 1.2.5, `=1`
  forces, `=0` off) and `:212-216` (keep: same wording).

## 3. Build, HIP, tests (house rules: sm_75 build + HIP syntax check; engine unit tests + serve.test_server/test_priority)

* **Build**: NEW dir `scratch/build-sm75-g8`, `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_BUILD_TESTS=ON -G Ninja` (nvcc 13.1), `--target maya-ds4` -> **`saguaro-ds4` built clean for
  sm_75**; `--version` runs (`1.2.5-dev (build 6779dbdb9c04)`). Only pre-existing `#177-D` warnings from
  `src/kernels/cuda/exl3.cu`; a forced recompile of the touched `src/ds4/ds4_main.cpp` produced zero
  warnings.
* **HIP syntax check**: `tools/hip_syntax_check.py` cannot run here - ROCm's clang is absent
  (`/opt/rocm/llvm/bin/clang++` not found; same limitation the base branch's report hit). What ran:
  `tools/check_hip_compat.py` -> **exit 0** ("every CUDA name and header the HIP build compiles has a
  mapping, and no inline PTX"). The change is host-side `getenv`/`atoi` plus comments - no CUDA/HIP API
  touched; the HIP load keeps its documented whole-allocation route (`el_open` refuses without VMM) and
  slots are host+disk state, arch-independent.
* **Tests run, one module at a time, nothing else, no GPU:**
  * `python -m unittest serve.test_server` - **OK** (183, 64.5 s)
  * `python -m unittest serve.test_priority` - **OK** (80, 107.9 s)
  * `python -m unittest serve.test_ds4_restore_points` - **OK** (9)
  * `python -m unittest serve.test_ds41_conformance` - **OK** (36)
  * `python -m unittest serve.test_ds4_vision` - **OK** (5, 2 skipped)
  * the DS4 host unit tests, built from the sm_75 tree, run one at a time - **all exit 0**:
    `ds4_path_policy_test`, `ds4_draft_placement_test`, `ds4_prefill_stats_test`, `ds4_pcie_test`,
    `ds4_ram_slice_test`, `ds4_watchdog_test`, `ds4_marks_test`, `ds4_logprobs_test`, `ds4_ablate_test`,
    `ds4_engram_reader_test`, `ds4_multi_attn_plan_test`, `ds4_prompt_mem_test`,
    `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, and `suffix_drafter_test`.
  * the `.cu` device tests were not run - no GPU per the plan.

## 4. Card test after this (manager) - what a card test must check

1. **Defaults speak, nothing set**: start `saguaro-ds4 --serve` on an MXFP4 GGUF pack without the two envs:
   the load prints the elastic line ("their whole contexts X GB -> a shared pool of Y MB" + the
   experts-in-VRAM old/new counts, base report §2) and the start prints `NOTE sessions: folder ... -
   conversation(s) kept` (first run: 0 kept); READY keeps its `stop multi=n [keepread]` shape.
2. **Reuse with the default**: `tools/ds4/slot_keep_test.py` run with the env *unset* must match what it
   records with `=1` today: A/B/A alternating - A's next turn reports `reused` > 0 and its answer equals
   the no-keep (`=0`) reference answer, token for token (results unchanged). QUIT, restart: the folder's
   note says the earlier conversation was kept, and A's turn reuses across the run boundary.
   `tools/ds4/parallel_test.py` slots-mode the same with the env unset.
3. **Explicit 0 off, both engines switches**: `SAGUARO_DS4_SLOT_KEEP=0` - no folder touched, no slot lines,
   a displaced prompt reads from token 0, and (Linux) a SIGTERM ends the process as before;
   `DS4_ELASTIC_CONV=0` - caches whole, `mem_vs_ctx.py --contexts 262144,1048576` shows the old
   context-scaled cache rows. With both unset, `mem_vs_ctx.py` must look like the base report §4
   (identical GPU-used/RSS rows, "KV pool (MB)" equal at both contexts).
4. **Stop path with the new signal default** (see open question 1): with keep on (default) the engine
   ignores SIGTERM/SIGINT/SIGPIPE; the server stops it with QUIT and it must exit within
   `SAGUARO_ENGINE_QUIT_S` (50 s) writing its RAM slots out; a hung one is SIGKILLed (serve/server.py:1879).
   Verify a supervisor's stop (process-group SIGTERM) leaves the server healthy and the slots readable.
5. **Rigs where elastic cannot be on** (Maya/EXL3 pack, `--tp`, HIP, `DS4_ELASTIC_TAKE=0`): the load's
   whole-caches fallback line prints with a reason and the run serves; slots work there too (host state).
6. **Setup-written config**: after `saguaro.py` DeepSeek setup, `maya-ds4.json` `env` names
   `SAGUARO_DS4_SLOT_DIR=<model>/var/slots` (exists), carries no `SAGUARO_DS4_SLOT_KEEP` and no
   `DS4_ELASTIC_CONV`; a re-setup with a hand-set `SAGUARO_DS4_SLOT_DIR` or a `SAGUARO_DS4_SLOT_KEEP=0` in
   the env keeps them.

## 5. Files changed

* `src/ds4/ds4_main.cpp` - `slot_keep` default (`:853-854`), header and slot-block comments (`c099a8a6b`).
* `saguaro.py` - `write_config_ds4` slot folder (`:7017-7026`) (`6779dbdb9`).
* `docs/SETTINGS.md`, `docs/MODELS.md`, `docs/DIVERGENCE.md` - the rows above (`6779dbdb9`).

## 6. Open questions

1. **The default now implies the signal `SIG_IGN`** (`ds4_main.cpp:1350-1364` was gated on `slot_max > 0`,
   which the default turns on): a bare `saguaro-ds4 --serve` in a terminal no longer dies on Ctrl+C -
   end it with `QUIT`, Ctrl+D, or the server (which escalates to SIGKILL). That is exactly what the QFN
   line's server has been shipping as its default (`engines/qfn/serve/server.py:4369-4372`,
   `DS41_SLOT_KEEP_DEFAULT`), and it protects the QUIT-time slot writes; keep it, or move the signal block
   under its own switch?
2. **Where the folder lives**: this setup names `<model>/var/slots`; the QFN line's server names
   `ds4-slots` next to the run log and caps the folder at `SAGUARO_DS4_SLOT_GB=2` (the engine's default
   is 16 GB). Converge on one place and one cap, or leave the shared-server config at the engine's 16?
3. **Default RAM footprint**: keep-on parks up to `SAGUARO_DS4_SLOT_CAP` (4) conversations in RAM by
   default - tens to hundreds of MB each. `SAGUARO_DS4_SLOT_RAM_GB` stays 0 (count-limited only), like the
   opt-in. Fine for the card test, or does Ken want a byte default sized off the rig's RAM?
4. **The `NOTE sessions:` line on every default start** (`ds4_main.cpp:1337-1340`): the server logs it;
   nothing parses it. Worth confirming on a card that no log-scraping monitor chokes on the new always-on
   note (the base's opt-in runs already produced it).
5. Base carry-over, unchanged here: forced `DS4_ELASTIC_CONV=1` without a lending tail refuses long
   prompts (base report open question 1), and the scores/bm slab is still context-sized (§3-7 there).
