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

(continued - steps 3-4 below)