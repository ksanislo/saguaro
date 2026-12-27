Verdict: MERGE-WITH-NITS

The diff under review (`git diff 113651b360..HEAD`) is `REPORT-qfn-u1-review-143.md` (+317 lines over five
commits, every one touching only the report - no code edits, as the plan requires). To check the report's claims I
read the code work it reviews (`5b06db11f4..113651b360`, 42 files) and re-ran the builds and the move proof myself
(CPU only; no engine started, no GPU test). The verdict is on the qfn-host-u1 code change the report reviews. The
report is accurate and complete: its findings F1/F2/F3 and its four plan-step analyses all check out against the
source, and none of the brief's binding FIX-FIRST triggers fires - no plan item was skipped or left undone, no test
assertion was weakened, and no new D-069 product-name decision was introduced. The nits below are why this is not a
clean MERGE.

## Findings

### Moderate

**F3 - the HIP syntax-check tool's pre-check fails on the branch's new `saguaro_qfn_host` target (false positive;
the code itself is HIP-clean).** `tools/hip_syntax_check.py` exits 1 in `scan_missing_gpu_runtime_links`, which
`main` runs first (`tools/hip_syntax_check.py:582`), before the compile sweep ever runs. The new `saguaro_qfn_host`
library compiles `models/qfn/qfn_host_engine.cpp`, which reaches `<cuda_runtime.h>`, and it carries the GPU runtime
only indirectly: `target_link_libraries(saguaro_qfn_host PUBLIC ${_qfn_program_libs})`
(`engines/qfn/CMakeLists.txt:1552`), where `_qfn_program_libs` is read back from `strata`'s `LINK_LIBRARIES` at
configure time (`:1551`). The tool's static scan (`_own_has`, `tools/hip_syntax_check.py:315-325`) recognises only a
direct `RUNTIME_TOKENS` link (`:65`) or a linked target's PUBLIC/INTERFACE chain to one; a `${...}` variable is
neither a token nor a known target, so the runtime target that `strata` itself links (`engines/qfn/CMakeLists.txt:1543`)
is invisible to it. Contrast `strata_exec` (`engines/qfn/CMakeLists.txt:1493-1497`), which links
`${_strata_gpu_runtime_target}` as a literal token the scan sees. The actual HIP compile is clean - I re-ran it (fresh
configure, `-DSAGUARO_QFN_HOST=ON`, rocm-7.1-syntax, `-fsyntax-only`, gfx1201): 8 of 8 changed-file compiles clean,
exit 0 (`scratch/review_hip.log`). Fix: teach the scan to resolve `${_qfn_program_libs}` (or special-case
`SAGUARO_QFN_HOST`), or seat the runtime target on `saguaro_qfn_host` the way `strata_exec` does. If CI gates on this
tool it must be settled before merge; otherwise it is a tooling nit. The coder reached the same conclusion and left
it as an open question (`REPORT-qfn-u1-review-143.md`, Step 5).

**Spec sizing is not gated behind the switch, so the feature-OFF path is not byte-identical.** `describe_config`
(`models/qfn/qfn_spec.hpp:335-353`) calls `size_weights` unconditionally (`:345`), and `describe_config` runs at family
registration (`models/qfn/register.cpp:15`) and in the `QfnModel::Impl` constructor (`models/qfn/qfn_model.cpp:32`),
neither of them behind `SAGUARO_QFN_HOST`. The declared weight/expert sizes are therefore computed even when the
feature is off, so the brief's "feature OFF must be unchanged (byte-identical paths)" holds only "nearly", as the
coder's Step 3 commit puts it. It is inert for serving: the declared sizes are not consumed by the Python
`serve/qfn_engine.py` path, `describe_config` is total (both `read_geometry` and `size_weights` are try/caught,
`models/qfn/qfn_spec.hpp:338-347`, so an absent or unreadable pack lands the empty/unsized spec, not a startup
failure), and `bind()` refuses by name when the switch is off (`models/qfn/qfn_model.cpp:89-91`). ref/RULES.md:7
flags unswitched work at registration; recommend gating the sizing behind the switch, or recording why the
unconditional pass is acceptable.

### Minor (nits)

**F1 - `qfn_engine.hpp` member declaration order contradicts the header's own claim.** The header
(`models/qfn/qfn_engine.hpp:6-8`) states each member is "made at the point its declaration stood" and "destroyed in
the reverse of the declaration order". Four pairs are declared out of `main()`'s original local order, so the claim no
longer holds: `stages` (`:174`) before `ple_emb_host` (`:191`); `split_search_state` (`:187`) before
`pipe_auto_layout` (`:193`); `metal_give_why` (`:237`) before `vram_reclaim` (`:247`); `xcache` (`:257`) before
`host_relief_scope` (`:261`). No observable behaviour change - the CUDA and HIP builds are clean, the move proof
passes, and these are independent data holders - but the comment is now inaccurate. Either restore the order or soften
the claim.

**F2 - `std::exit(2)` inside the library entry point, after process-wide side effects.** `QfnEngine::load_args` exits
the process on two argument faults: `models/qfn/qfn_engine.cpp:721` (a flag with no value) and `:1039` (a bad
`--draft`). By then `load_args` has already set process-wide state: `setvbuf(stdout, nullptr, _IONBF, 0)` (`:596`),
`async_log_install()` (`:604`), and the `SIGSEGV/SIGBUS/SIGABRT/SIGFPE/SIGILL` and `SIGUSR1` handlers (`:606`,
`:614`). A library entry point should not kill the host process. Unreachable from the model host today - `host_args`
(`models/qfn/qfn_host.cpp:25-62`) emits only well-formed key/value pairs and never `--draft` - so there is no
serving-path impact; it is a robustness concern for future callers. Prefer returning an error, or document the exit
contract at the entry point.

**Citation nit in the report.** `REPORT-qfn-u1-review-143.md` cites `std::atoll(t.name.c_str() + 4)` at
`models/qfn/qfn_spec.hpp:303`; it is at `:306` (`:303` is `tensor_payload_bytes`). The substance is right: `:307`
classifies `l >= n` as drafter and `:309` indexes `layer[(size_t) l]`, which is out of bounds for a negative `l` (a
malformed `blk.-...` tensor name) - a robustness nit that needs a malformed pack to trigger.

## Plan conformance

| Plan item | Status | Commit / evidence |
| --- | --- | --- |
| 1. Load move faithful: same order, values, failure paths, clean-up; nothing read before set or destroyed out of order | done | 24fa5b0936 (Step 1); `tools/qfn_host_move_proof.py` re-run OK; F1/F2 above are the two faults it names |
| 2. Hot paths: each former local now reached via reference/pointer in a per-token/per-layer loop, and register residency | done | 7ec4e466c6 (Step 2): scalars/pointers bound by value, references loop-invariant |
| 3. Host behind SAGUARO_QFN_HOST: off = today's path; on: two chats, a stop, a too-long prompt, no memory | done | 9ffa63f94b (Step 3); refusals by name verified in `models/qfn/qfn_model.cpp`; the unswitched sizing is reported above |
| 4. bench/qfn_host_u1_check.py: can it pass while something is wrong; what it leaves behind on stop | done | daa7c42e41 (Step 4): strict where it counts, tolerances named, SIGKILL orphans engines |
| Report format: faults first, file:line, an input that shows it, the fix | done | REPORT-qfn-u1-review-143.md (F1/F2/F3 with file:line); one citation line off, noted above |

Every numbered plan item is done; the coder left none undone. (The coder also added a Step 5 compile-check section,
54101618ae, beyond the plan's four items.)

## Rules checked

Rules checked: none touched - `plans/arch-next/SPEC-saguaro.md` is absent in this worktree, so there are no SPEC rule
ids to name. D-069 checked separately and clean: the only card identifiers in the change are the build targets
`sm_75` (CUDA, `-DCMAKE_CUDA_ARCHITECTURES=75`) and `gfx1201` (HIP); no decision reads a product name (T4, T40, P40,
RTX, 9070 ...).

## Checks re-run by this review (CPU only; no engine, no GPU test)

- CUDA build, fresh configure (`-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_QFN_HOST=ON`,
  nvcc 13.1.115, ggml `llama.cpp-3cf03257`): `strata` (saguaro-qfn) and `libsaguaro_qfn_host.a` build clean -
  255/255 edges, exit 0, 0 errors (`scratch/review_cuda_build.log`). The 10 compiler warnings are pre-existing style
  warnings in `layer.cpp` / `verify.cpp` / `conversation_file.cpp`, none of which the qfn-host work touched.
- HIP syntax check, fresh configure (`-DSAGUARO_QFN_HOST=ON`, rocm-7.1-syntax, `-fsyntax-only`, gfx1201): 8 of 8
  changed-file compiles clean, exit 0 (`scratch/review_hip.log`). The official `tools/hip_syntax_check.py` still exits
  1 at its pre-check (F3 above).
- Move proof: `python3 tools/qfn_host_move_proof.py` -> OK (all five load steps, `load_helpers.cpp` and `main()`
  line-equal), exit 0.
- Locks / threads / stdout: the load move adds no nested acquire of a non-reentrant lock; the process-wide side
  effects it does add (unbuffered stdout, the async log's threads, the signal handlers) are F2's subject, and they
  run in the host path (feature on), not the feature-off path.
- Tests: the code work's test edits are path/mirror updates that follow the load half into `models/qfn/`
  (`serve/test_paul_kv_180k_2.py`, `tools/test_crash_trace_page_parity.py`, `tools/qwen4/test_qwen4_tools.py`,
  `tools/test_settings_readers.py`); no assertion was dropped or weakened - each still pins the same property at the
  new site. `serve/qfn_engine.py` is not in either diff, so the generated file is untouched.
- No paths outside the repo and no secrets in the diff or the report.

## GPU tests left to the manager

The card test `bench/qfn_host_u1_check.py` and any on-device QFN host run need a GPU and are left to the manager;
this review is CPU-only and started no engine.

## Blockers

None. No BLOCKED.md written.