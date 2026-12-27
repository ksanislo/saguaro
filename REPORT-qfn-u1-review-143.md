# qfn-u1-review-143 - review of Qwen's first step onto the shared model host

Reviewed `git diff 5b06db11f4..HEAD` (19 commits, 42 files) as a stranger's work; ref/REPORT-qfn-host-u1-143.md is
what is claimed. CPU only, no engine started. Faults first, then the four plan steps, then tests and open questions.

## Faults

### F1 (minor, claim inaccurate): LoadState's member order is not quite main()'s old declaration order
`models/qfn/qfn_engine.hpp:7-8` claims members are "in declaration order ... destroyed in the reverse of the
declaration order" and the unit report repeats "Members are in declaration order, so they are destroyed in the old
order." Four pairs of non-trivial members are ordered differently in the header than in the moved text (which keeps
the old order - `tools/qfn_host_move_proof.py` re-run here: OK for all five steps, the helpers and main() after the
load):

| moved text (old order) | qfn_engine.hpp |
|---|---|
| `ple_emb_host` (qfn_engine.cpp:3222) before `stages` (:3559) | `stages` (hpp:174) before `ple_emb_host` (hpp:191) |
| `pipe_auto_layout` (:3767) before `split_search_state` (:3851) | `split_search_state` (hpp:187) before `pipe_auto_layout` (hpp:193) |
| `vram_reclaim` (:5181) before `metal_give_why` (:5185) | `metal_give_why` (hpp:237) before `vram_reclaim` (hpp:247) |
| `host_relief_scope` (:6008) before `xcache` (:6131) | `xcache` (hpp:257) before `host_relief_scope` (hpp:261) |

Input that shows it: none observable - every pair's destructors are independent (a `std::function`/`std::string`
destructor never touches the other's storage; `stages`' GpuStage destructors free device memory, `ple_emb_host` is a
host vector). The `host_relief_scope`/`xcache` pair is the only one that changes when something *can* observe: in
the old order `xcache` was destroyed while the host-relief hook was still installed, in the new order the hook is
cleared first. The hook (set at qfn_engine.cpp:5952) reads `srcp` and `ple_table` and is called only from runtime
paths (engines/qfn/src/core/layer.cpp:1361,1739,1878), never from a destructor - so neither order is observable.
The fix: reorder the four hpp members to the moved text's order, or soften the hpp comment to "declaration order
except four harmless pairs". No code change is required for correctness.

### F2 (minor, robustness): the load can still `std::exit(2)` the host process
`models/qfn/qfn_engine.cpp:721` (a flag with no value: `"... needs a value"`) and `:1039` (a bad `--draft` value)
keep the old span's two `std::exit(2)` sites in argument parsing. Standalone that is fine; on the model host (`SAGUARO_QFN_HOST=1`)
`QfnModel::bind` -> `Engine::load` -> `QfnEngine::load` runs inside the server process, and a malformed
`SAGUARO_QFN_HOST_CONFIG` args list that reaches one of these exits takes the whole host with it. Today
`host_args()` (models/qfn/qfn_host.cpp:51-62) only emits well-formed pairs, so it cannot fire - the fix is to make
the moved parse return 2 instead of exiting when built into the host (or to validate in `host_args()` first).
Also note `load_args` installs `SIGSEGV/SIGBUS/SIGABRT/SIGFPE/SIGILL/SIGUSR1` handlers, `async_log_install()` and
`setvbuf(stdout, _IONBF)` (qfn_engine.cpp:596-615) inside the host process when the switch is on - the host's own
signal dispositions and stdout buffering are replaced. That is a behaviour change of the host, not of QFN alone;
it should be named in the unit's "what the host gets" list.

### F3 (moderate, check-tooling regression): the branch breaks `tools/hip_syntax_check.py`'s pre-check
The new `saguaro_qfn_host` target (engines/qfn/CMakeLists.txt:1545-1553, added by 5c4850b277) makes the HIP syntax
check tool exit 1 at its static pre-check, before it configures:
```
FAIL engines/qfn: saguaro_qfn_host - ../../models/qfn/qfn_host_engine.cpp reaches <cuda_runtime.h>, the target
does not link ${_strata_gpu_runtime_target} (or a target whose interface carries it)
```
Two independent causes, both in the branch's interaction with the (unchanged) tool: (1) the `if(SAGUARO_QFN_HOST)`
guard is undecided to the scan - `HIP_CONFIG` (tools/hip_syntax_check.py:60) does not list `SAGUARO_QFN_HOST` and
the tool's own `configure_args` (:467-481) never sets it - so the target is over-scanned ("an undecided guard can
only over-scan" :59-60) even though the tool's configure does not build it and its `compile_commands.json` carries
no entry for `qfn_host_engine.cpp`; (2) the target's runtime link is indirect - `PUBLIC ${_qfn_program_libs}`
(:1552), where that is `get_target_property(strata LINK_LIBRARIES)` (:1551) - and the scan matches literal tokens
only (`RUNTIME_TOKENS` :65), so it cannot see through to `strata_hip_runtime`. **The HIP build itself is correct:**
`strata_hip_runtime` is an INTERFACE target carrying the ROCm include path (engines/qfn/cmake/hip_backend.cmake:109-127)
that strata links (:1543), so the host library's PUBLIC link of strata's libraries gives its compile the path -
verified in Step 5 (8 of 8 changed files clean for gfx1201). Input that shows it:
`python3 tools/hip_syntax_check.py --rocm <toolchain> --ggml <pin> --arch gfx1201` exits 1 on this branch and 0 at
the base (no such target). Fix (one line, branch side, the strata_exec pattern at :1496): add
`target_link_libraries(saguaro_qfn_host PUBLIC ${_strata_gpu_runtime_target})` guarded on
`if(DEFINED _strata_gpu_runtime_target)`, so the scan sees the literal runtime token. (The alternative is tool-side:
resolve `${_qfn_program_libs}`, or warn instead of hard-fail on an over-scanned target the configure does not build -
but the tool is shared infrastructure this branch should not have to change.) Note: the unit report's line 40 ("HIP:
a syntax check ... passes") is true of the code but does not mention that the tool is now blocked; it is only
reproducible by a manual configure such as Step 5's.

## Step 1 - the load half moved out of generate.cpp

Method: re-ran `python3 tools/qfn_host_move_proof.py` (OK: load_args 1853 lines, load_weights 1457, load_sessions
1299, load_tiers 1434, load_graphs 1221, load_helpers.cpp 711, main() after the load 21682 - all equal), then
checked what the proof does not cover: lifetimes, ordering, early returns.

- **Same order, same values.** The moved text is line-equal to `5b06db11f4:generate.cpp :1869-:9132` apart from
  the 21 seams (each a `LoadState` declaration or a guard relocation, spelled out in the tool). The 1a hand-off
  (qfn_engine.cpp:2447-2464) copies load_args' locals into the state at the point the old span ended; steps 1b-1e
  bind references to the state under the old names (qfn_engine.cpp:2477-2492 etc.), so every read/write lands on
  the same value at the same point.
- **Nothing read before it is set.** Every `std::optional` main() dereferences (generate.cpp:976-1131: `*st.options`,
  `*st.g`, `*st.spec`, `*st.wt`, `*st.native_dense`, `*st.ss`, `*st.db`, `*st.ple_table`, `*st.split_search_state`,
  `*st.plan_limits`, `*st.mtp`, `*st.mtp_pass_runner`, `*st.native_head`, `*st.src`, `*st.arena_src`, `*st.xcache`,
  `*st.pool`, `*st.remote_experts`, `*st.peer`, `*st.drive`, `*st.lookahead`, `*st.gr`, `*st.sp`, `*st.loop_scratch`,
  `*st.tgraph`, `*st.thits`, `*st.token_phases`, `*st.df2`, `*st.dm`) is `emplace()`d unconditionally at the point
  its old declaration stood (qfn_engine.cpp:715, 2497, 2789, 2889, 2905, 3168, 3208, 3221, 3851, 4595, 4653, 4655,
  4657, 4674, 5199, 5327, 5403, 5933, 6131, 7130, 7219, 7238, 7256, 7416, 7491, 7821, 7832, 7846, 7933), and
  `load()` only reaches main()'s binds after all five steps returned 0 with `loaded` (qfn_engine.cpp:581-589).
  `state_.draft_geometry` points at a function-local `static` (qfn_engine.cpp:4662), so the pointer bind is safe.
  The value-bound scalars (`tok`, `total_ms`, `ttft_ms`, `hdr_written`, ...) are copied into main() and mutated
  there; nothing reads them back out of the state (grepped: no `st.X` reads in the serve loop beyond the binds).
- **Same failure paths.** The span's seven top-level `return 0` CLI modes (--version :637, --families :642, --help
  :725, --dump-facts :1168 in load_args; the graph bench :7730, --graph-only :7760, --gpu-only-full :7812 in
  load_graphs) all sit before `args_done`/`graphs_done`, so `load()` stops and main() exits 0 - the old
  `return 0` from main(). The other `return 0`s in the span (qfn_engine.cpp:4546, 4549, 5953, 6156) are lambda
  returns, not step exits. Failure `return 1/2` sites are the moved text itself. `std::exit(2)` sites: see F2.
- **Same clean-up on early return.** An early failure returns from the step, `load()` returns, main() returns;
  `engine` is main()'s first local (generate.cpp:972), so the constructed `LoadState` members are destroyed exactly
  when main()'s frame went away in the old code, in reverse declaration order - with the four exceptions of F1, all
  unobservable. The three scope guards (`HostReliefScope`, `ScratchFree`, `TokenGraphFree`) are state members now;
  their fire order among themselves and relative to `ple_table`/`src`/`loop_scratch`/`tgraph` is preserved
  (hpp:170/254/255 before 261; 291/292 and 293/294 paired). `TokenGraphFree` gained the null check
  (hpp:109-112) - needed because the member now default-constructs before its `p` is set.
- The four lambdas both halves use (`eslot_dev`, `solo_host_fit`, `run_head`, `res_put`) stand word for word in
  main() (generate.cpp:1136, 1143, 1202, 1225) and in the load (qfn_engine.cpp:4219, 4836, 7463, 7840); their
  captures resolve to main()'s binds there and to state references in the load. `main_vram_fit`, `ram_reclaim`,
  `vram_reclaim` were `std::function`s before (old :6368-6380) and are assigned in the serve loop as before
  (generate.cpp:8127, 16136, 16274 = old :16011, :24020, :24158).

Verdict: the move is faithful. F1 is a comment/claim inaccuracy, F2 a host-side robustness note.

## Step 2 - the hot paths: locals behind references or pointers

main() binds the load's handed-over values at generate.cpp:976-1134: 62 by value, ~55 by reference. The split is
the answer to "can the compiler still keep it in a register":

- **Every scalar and every pointer is bound by value** - `primary_device`, `K`, `n_vocab`, `d_logits`, `d_next`,
  `d_emb`, `d_parts` (:1019), `d_mrope`, `d_res`, `token_stream`, `main_stream`, `main_cs`, `sbuf`, `arena`,
  `routing`, `dump`, `layer_dump`,
  `pool_fn`, `hit_fn`, `pool_user`, `tok`, `total_ms`, `prefill_ms`, `ttft_ms`, `t_start`, `n_prompt`,
  `hdr_written`, `spec_*`, `kv_host_*`, `fast_lane_max`, ... (generate.cpp:977-1134). They are main()'s locals
  exactly as the compiler had them before; nothing regressed from register to memory.
- **What is behind a reference** is class objects and containers only: `o`, `err`, `g`, `spec`, `wt`,
  `native_dense`, `ss`, `db`, `ple_table`, `stages`, `split_search_state`, `bslot_ss`, `plan_limits`, `fl_fixed_ms`,
  `mtp`, `df2`, `dm`, `slot_mtp`, `mtp_pass_runner`, `native_head`, `main_vram_fit`, `ram_reclaim`,
  `vram_reclaim`, `logits`, `draft_geometry`, `src`, `arena_src`, `xcache`, `pool`, `remote_experts`, `peer`,
  `drive`, `lookahead`, `gr`, `sp`, `produced`, `loop_scratch`, `tgraph`, `host_res`, `thits`, `token_phases`,
  `hdr`, `remote_dev`, `split_at`, `split_devs`, ... The per-token plain-generate loop touches `o`, `sp`
  (`sp.counter = ...`, generate.cpp:21745), `ss` (`ss.ple_prev`, :21800), `token_phases` (:21776), `produced`
  (:21789) and the by-value scalars above; the token-graph and spec paths add `gr`, `tgraph`, `loop_scratch`,
  `thits`, `logits`.
- **Register reasoning:** every one of these references is loop-invariant - the references bind once at the top of
  main(), the `QfnEngine` is main()'s first local and lives to the end of main(), and a reference cannot be
  re-seated - so the target address is known for the whole serve loop and the compiler keeps it in a
  callee-saved register (or rematerialises it from the constant engine base). The field access itself is
  `[base+disp]`, the same one load the old `[frame+disp]` was. In the old code these objects' addresses already
  escaped to the engine calls everywhere, so no field of any of them could live in a register across a call in
  either version. No value moved from "register" to "memory"; the worst case is one hoistable address load per
  reference at its first use in a loop.
- The per-layer loops are inside the engine (`session_replay*`, `expert_pool_dispatch*`) and see the same
  function pointers (`pool_fn`, `hit_fn`) and the same `pool_user` (a `void*` to the `Drive` in the state,
  qfn_engine.cpp:7396) as before - the `Drive` object moved from main()'s frame to the state, its address is
  handed over the same way.

Verdict: no expected codegen regression; consistent with the unit report's "Reasoned, not measured: the card
test's speed step decides." (The card test's speed step is owed - see the report's last section.)

## Step 3 - the host code behind SAGUARO_QFN_HOST

### Off
- Compile switch off (`SAGUARO_QFN_HOST` CMake option, default OFF): no `saguaro_qfn_host` target, nothing linked
  into `saguaro-model`, no `SAGUARO_QFN_HOST_ENGINE`, so `app/model_host/main.cpp` never calls `set_host_engine`
  and `host_engine()` stays null (CMakeLists.txt:4043-4046, main.cpp:26-29). Env switch off: `bind()` refuses by
  name (qfn_model.cpp:89-91) and the LegacyDriver path serves QFN, as before. `CudaStep::window_commit`'s new body
  (step_cuda.cpp:69-74) and `Verifier::device_logits` (verify.hpp:140-144) are reachable only from the host path -
  the one other `window_commit` caller (verify.cpp:4378) is inside `#if defined(SAGUARO_GPU_METAL)` - so no
  existing behaviour changes.
- **Not exactly today's path in one respect:** `describe_config()` now sizes the spec's weights
  (`size_weights`, qfn_spec.hpp:292-327 - opens the pack's GGUF, fills the `must`/`experts` bytes that were 0 at
  the base). It runs at registration (`register_family(kFamily, &describe_config, ...)`, register.cpp:15) and in
  `QfnModel::Impl`'s constructor (qfn_model.cpp:32) with or without the switch - the family's declared byte counts
  change on every build, and ref/RULES.md:7 says "Every change behind its own switch, OFF until measured". The
  sizing is inert for serving (bind() still refuses with the switch off) but it is a visible, unswitched change.
  Also `bind()`'s refusal message differs from the base's MU-6 text (behaviour identical), and the `qfn_model`
  library now compiles `qfn_host.cpp` (inert when off). `size_weights` itself: `std::atoll(t.name.c_str() + 4)`
  (qfn_spec.hpp:303) classifies any `blk.<l>` tensor with `l >= n_layers` as drafter - a file with more `blk`
  layers than the geometry would misprice them; a negative `l` would index `layer[]` out of bounds (no real GGUF
  does that). Minor.
- `saguaro-qfn` itself has no switch - it always runs the moved load (the unit's point; step 1 found it faithful).

### On (`SAGUARO_QFN_HOST=1`, GPU build with `-DSAGUARO_QFN_HOST=ON`)
- **Two chats:** `bind()` refuses `--parallel > 1` (qfn_model.cpp:97) and any card but 0 (:95); `HostLoop` drives
  `lanes() == 1` (model.hpp:497 default, clamped at host_loop.cpp:185). One `QfnModel`, two conversations:
  `hold()` (qfn_model.cpp:36-50) - a request at pos 0 **resets the session and takes it over** (the first
  conversation's session is gone, silently), a continuation of another conversation at its position is refused by
  name (G4: state parts unbound). Interleaved chats therefore cannot be served; sequential ones can. Two
  `QfnModel` instances would each load the full pack onto card 0 - the second bind fails in the engine's OOM
  wait. The unit's text says "one greedy chat"; the silent pos-0 takeover is worth naming in it.
- **A stop:** `prefill()` checks the flag at 4-token window boundaries and returns `stopped` with `done = at`,
  keeping the completed prefix (qfn_model.cpp:137-142; the CPU test covers `done == 4`). `decode()` never reads
  the flag - one token always completes; the host cancels at the step boundary (host_loop.cpp:272, 341). A window
  that fails leaves `pos == -1` (`run()`, qfn_model.cpp:53) so the conversation can only start over from pos 0 -
  conservative, and commented as such.
- **A too long prompt:** no host-side check against `max_context`. The session is carved with it
  (`window_init(..., st.options->max_context, ...)`, qfn_host_engine.cpp:60); a prompt past it fails when the
  session's growth is refused (`window_run` -> `err` -> `Status::fail`) - a clean refusal is expected but
  untested: no card run exists, the bench uses short prompts, and the unit's text says "Short prompts only". The
  prompt pipe (the engine's real prefill path) is Unit 2; until then prompts go through 4-token decode windows
  (`kHostWindow`, qfn_host.hpp:33) - 2K tokens is 512 window runs. Slow, and the report says so.
- **No memory:** at load, the engine's OOM retry (`arena_malloc_wait`, qfn_engine.cpp:540-577) sleeps 500 ms per
  round inside `bind()` - the host thread blocks for the whole wait before `Status::fail`. At run time: expert
  pool failure (`d.failed`, qfn_host_engine.cpp:92), non-finite logits (:93) or a CUDA error all become
  `Status::fail`. There is no elastic K/V and no tier give-way on this path (the file's header comment says so) -
  a conversation that grows past its carve fails instead of giving way.
- **Process-wide side effects (see F2):** `load_args` installs the five fatal-signal handlers plus SIGUSR1,
  `async_log_install()` and `setvbuf(stdout, _IONBF)` inside the host process (qfn_engine.cpp:596-615), and the
  two `std::exit(2)` parse sites remain (unreachable from `host_args()`'s well-formed pairs today).
- **Teardown order is right:** `Engine`'s members (qfn_host_engine.cpp:111-116) destroy `ver_`/`step_` before
  `engine_`, so the window never outlives the state it points into; a failed `load()` destroys the partial
  `LoadState` (CUDA resources) with the `Engine`. `bind()` twice is unguarded (the old engine is destroyed, a new
  one loaded) - the host binds once; noted.
- **The switch is logged** (qfn_model.cpp:118, "[host] SAGUARO_QFN_HOST=1: ...") - ref/RULES.md:7's one line.
- `logits()`'s on-device path (qfn_host_engine.cpp:97-103) copies with `cudaMemcpyDeviceToDevice` from the
  verifier's card logits into `w.rows`; correct for `Where::kDevice`, and for `Where::kUnified` the dst is
  managed memory - a D2D copy onto a managed pointer works under UVA but is outside the strict API contract.
  `Where::kHost` goes through `window_copy_logits`. Minor portability note, Linux-only target today.

## Step 4 - bench/qfn_host_u1_check.py: can it pass although something is wrong? what does it leave behind?

The script's own logic is tested over a fake engine (bench/test_qfn_host_u1_check.py - not run here, the plan names
no test module; read instead): log/ids/speed comparison semantics, config filtering (secrets dropped, `--vision`
and live folders out), and six failure modes plus out-of-time, each asserted to FAIL and to leave no child running
and no hold file (test_qfn_host_u1_check.py:116-117).

### Can it pass although something is wrong
The core comparisons are strict - `compare_ids` demands the exact token ids (qfn_host_u1_check.py:107-113), the
restart step demands the same ids and the same `ctx_reused` count from disk (:440-444), the load log demands the
same lines with the same numbers (:80-104) - so a behavioural change in the moved load fails it. The ways through:

1. **By-design tolerances** (each documented in the docstring):
   - speed within 1 % of old PASSes (`BAND`, :124-126); a slower new build PASSes if the slowdown is <= 1 %.
   - the old build's own two starts free a "loose" column: any number in a log column the old build does not
     repeat between its starts is not compared (:90-98) - a regression that only changes a run-to-run-varying
     number (free VRAM MiB and its kin) passes the load step; greedy/restart/speed still guard it.
   - the host step tolerates the last token: with `len(ids) >= len(want) - 1` it compares prefixes (:397-398) - a
     host that answers 127 of 128 tokens PASSes if the first 127 match (the comment: the two paths may count the
     end token differently).
2. **Coverage gaps that can hide a fault:**
   - `step_cli` runs on the first set only (:415-416): the pair set's `--layer-split auto` config never sees the
     `--version/--help/--plan/--graph-only` comparison.
   - the host step (:448-449) runs once, on the short prompt only, `--parallel 1`, one card: the host's 32K
     prompt, restart, stop and too-long-prompt paths are not in the card test at all - consistent with the unit's
     "one greedy chat", but the host step cannot show a fault there.
   - `chats()` parses the engine's lines positionally (`int(f[1])`, :245-255): a protocol change that keeps the
     line count crashes the script with an uncaught `ValueError`/`IndexError` (exit 1, traceback) rather than a
     clean FAIL - noisy, not a false pass.
   - `child_env` (:154-163) strips every ambient `SAGUARO_*` switch except the hold token and keeps only the
     config's `env`: an engine whose production behaviour depends on an ambient switch the config does not carry
     is not what the test runs.
3. **Not a false pass, but worth knowing:** `compare_speed` returns LOOK (exit 2, undecided) when the old
   build's own starts are > 1 % apart (:126) - on a noisy machine a real 5 % slowdown can come back LOOK, not
   FAIL; the exit code still refuses to call it a pass.

### What it leaves behind if it is stopped
- **Ctrl-C / any exception:** `main()`'s `finally` stops every child (TERM 30 s, then KILL 30 s, :181-191,
  497-503) and releases the card hold; the step_host watchdog timer is cancelled in its `finally` (:392-393).
  Clean.
- **SIGKILL of the script:** the engines are direct children with no `PR_SET_PDEATHSIG` and no process-group
  kill - they are orphaned and keep the cards until someone kills them. The hold does not block anyone for long:
  `card_hold` ignores a hold whose process is gone or whose `timeout_s` (minutes x 60 x sets, :481-482) expired
  (tools/card_hold.py:18). This is the one rough edge; a `start_new_session=True` + `killpg`, or a pid file in
  `--work`, would cover it.
- **Always, by design:** `--work` keeps the logs, the session folders and a copy of the expert profile per arm
  (:408-413) - evidence, never cleaned. A killed `step_host` leaves `host.log` and whatever the session dir held.
- `stop_child` gives up after 60 s per child (an unkillable D-state engine would linger); the `Engine.log` file
  handle of a start that never reaches `quit()` closes at process exit.

## Step 5 - the compile checks (HIP and CUDA), which the brief requires and the plan does not name

### HIP - the tool refuses (F3); the check reproduced by hand, clean
The tool exits 1 at its pre-check (F3), so it produces no `compile_commands.json`. I ran the check it would have
run, by hand: a real CMake configure of `engines/qfn` under `MAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF`, gfx1201,
the pinned ggml - the tool's own `prepare()` and `run_configure()` (scratch/hip-manual), with `-DSAGUARO_QFN_HOST=ON`
added so the host engine is in the database the tool's configure omits - then `-fsyntax-only` (the tool's own
`entry_command`) on every database entry for the five changed files:

    == 8 of 8 changed-file HIP compiles clean ==   (generate.cpp, load_helpers.cpp, step_cuda.cpp,
                                                    qfn_engine.cpp, qfn_host_engine.cpp; the program files
                                                    appear once per target that compiles them)

No GPU, no link. None of the five is HIP-free, so the brief's "files with no HIP part need no check" does not
apply to any of them; the ref report names the same five.

### CUDA - the touched targets build and link, clean
Configured `engines/qfn` standalone (the tree it lives in) with `-DSAGUARO_ENABLE_CUDA=ON
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_GGML_DIR=<the pin>
  -DSAGUARO_QFN_HOST=ON` (scratch/qfn-cuda), then built the two targets the change touches,
`ninja strata saguaro_qfn_host -j 6` under `nice -n 10`: **completed, 0 errors** (the last executed edge was the
`saguaro-qfn` link). All five changed files
compiled under nvcc 13.1 (generate.cpp 1x, load_helpers.cpp 2x, step_cuda.cpp 1x, qfn_engine.cpp 2x,
qfn_host_engine.cpp 1x), the `saguaro-qfn` executable (the `strata` target) linked, and `libsaguaro_qfn_host.a`
archived. The only warnings are benign unused-variable/function ones (#177-D) in s2_gemv_quads.cu and gdn.cu - not
changed files. Neither binary was run (no engine start, no GPU).

Scope note: this compiles and links the engine and archives the host library. The full top-level `saguaro-model`
executable link (the ref report's "saguaro-model ... compile and link") was not reproduced here - it is the
integration build, and the host library it links compiled and archived clean. Every changed file is covered.

## Tests run and their results (this review, CPU only)
- `python3 tools/qfn_host_move_proof.py` - OK (load_args 1853, load_weights 1457, load_sessions 1299, load_tiers
  1434, load_graphs 1221, load_helpers.cpp 711, main() after the load 21682 - all equal to `5b06db11f4:generate.cpp`).
- HIP syntax check (Step 5, manual) - 8 of 8 changed-file compiles clean for gfx1201. The tool itself refuses to run
  (F3).
- CUDA build (Step 5) - `strata` + `saguaro_qfn_host`, nvcc 13.1 sm_75, completed with 0 errors; `saguaro-qfn`
  linked, `libsaguaro_qfn_host.a` archived.
- Read, not run (the plan names no test module): bench/test_qfn_host_u1_check.py, qfn_spec_test, qfn_store_test,
  qfn_engine_test, tools/test_settings_readers, tools/check_non_linux.py.

## GPU tests owed to the manager (need a card; not run here, per the brief)
- `bench/qfn_host_u1_check.py` - the unit's card test: old vs new build over the load log, greedy ids, restart,
  speed and the host step. This is what decides Step 2's "reasoned, not measured" codegen question and exercises
  Step 3's host paths. Run per its docstring on a free card (it takes a card hold; it stops its children on Ctrl-C
  but orphans them on SIGKILL - Step 4).
- The host's too-long-prompt, 32K, stop and restart paths (Step 3) are not covered by the card test's short-prompt
  host step; a card run with a long prompt would cover them.

## Open questions
1. (F3) Should the one-line runtime link go into the branch, or should the tool learn `${_qfn_program_libs}` / stop
   hard-failing on an over-scanned target its configure does not build? Until then `tools/hip_syntax_check.py` is
   red on this branch.
2. (F1) Reorder the four `LoadState` hpp members to the moved text's order, or soften the header comment?
3. (F2) Should the moved parse return 2 instead of `std::exit(2)` when built into the host, and should
   `load_args`'s signal-handler / `setvbuf` side effects be listed under "what the host gets"?
4. (Step 3) The unswitched `size_weights` in `describe_config()` changes every build's declared byte counts
   (ref/RULES.md:7 "OFF until measured") - intended, or should the sizing sit behind the switch?
5. (Step 3) The host's silent pos-0 session takeover (`hold()`, qfn_model.cpp:36-50) - name it in the unit's text?
6. The full `saguaro-model` link (the ref report's claim) was not reproduced here; if the manager wants it, it is a
   top-level CUDA build with `-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON`.