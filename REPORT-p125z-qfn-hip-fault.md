# REPORT-p125z-qfn-hip-fault — sticky device faults end the engine; who writes host memory

Branch `saguaro/q1-p125z-qfn-hip-fault`. Plan: `PLAN-p125z-qfn-hip-fault.md` (+ the 18:02 manager addendum on
Inkling). Two commits: Part 1 (`7c96adf64`), Part 2 logging (`6fd598552`). No GPU and no servers were used;
checks run are listed at the bottom.

## Part 1 — a sticky device error must not leave a zombie engine (shipped)

**What changed**

- `engines/qfn/include/strata/core/device_error.hpp` (new):
  - `device_error_is_sticky(cudaError_t)` — classifies the context-poisoning codes by their **values** (the
    CUDA and HIP enums share the 700-719 numbers; not every name exists on both sides): 700
    `cudaErrorIllegalAddress`/`hipErrorIllegalAddress` (the P125z fault), 702 launch timeout, 710 assert,
    716 misaligned address, 717 invalid address space, 718 invalid PC, 719 launch failure
    (`hipErrorExecFailed`). Deliberately **not** sticky: 2 OOM, 701 "too many resources for launch", 712/713
    host-register bookkeeping, 600 not-ready, 999 unknown — the refusals a serving engine must live through.
  - `device_fatal_if_sticky(call)` — **peeks** (`cudaPeekAtLastError`, never `cudaGetLastError`: a
    non-sticky pending error must stay pending for its own checker; a sticky one cannot be cleared), prints
    one `FATAL sticky device error at <call>: <string> (<name>, code N)...` line on stdout (protocol, the
    session-restore FATAL convention) mirrored to stderr as `saguaro serve: FATAL ...`, and `std::_Exit(1)`
    (P124s' rule: never unwind onto a dead context; `serve/server.py` restarts on the non-zero exit — the
    conversations are on disk). No Python-side change was needed: the pump already ends every waiting request
    on EOF and reloads the engine; the FATAL line is for the log and the classification.
- `engines/qfn/src/program/generate.cpp` — the serve loop checks at the top of every request pass
  (`:20129`, the catch-all: a fault that surfaced mid-request behind a swallowed ERR ends the engine before
  the next request), and every "no VRAM/RAM is left" site reports the real fault instead of the memory
  message when the context is gone: solo request start `:20937`/`:20953` (the 20925 line the card names),
  read-path `:22215`/`:22223`, reply-grow `:24215`, batch slot fit `:15010` and grow `:15060`.

**Tests** — `engines/qfn/tests/core/device_error_test.cpp` (registered in `engines/qfn/CMakeLists.txt`
beside `vmm_test`): pure value checks, no GPU, no device call. Result: `device_error_test ... Passed`
(ctest, 0.00 s). Full engine target `strata` (+ `strata_kq`, `strata_kq_tab`) compiles and links with all of
this at sm_75 (see Checks).

## Part 2 — every kernel that WRITES host-mapped memory, and the ranked candidates

The fault signature: a shader writing (`RW: 0x1`) a host VA with no GPU mapping (`MAPPING_ERROR`). With KV
streaming that address is inside a host copy's `MAP_NORESERVE` mmap: the whole range is host-valid, only the
**registered pieces/prefix** have a GPU mapping — so the signature means *a registered range that was
unregistered while a kernel still wrote it*, or *a write past the backed run into an unregistered piece*. A
write past the mmap end would SIGSEGV the host instead; a read gives `RW: 0x0`. All writers below are the
kernel-store kind (not `cudaMemcpyAsync`, which is SDMA and cannot raise a UTCL2 client fault).

### The writer list (file:line — what it writes — which thread/stream)

**A. The K/V append epilogues (the "write epilog / host copy rows")** — host stores are unconditional when
the state streams (host is authoritative; the VRAM page is only written when resident):

| site | writes | thread / stream |
|---|---|---|
| `src/kernels/cuda/kv_q8.cu:69-72`, `kv_q4.cu:115-116,136`, `qsa.cu:138-141` | the kernel bodies: `host.k_*/v_*[row(pos)]`, row from the token position | (bodies of the launches below) |
| `src/prefill/prefill.cpp:3958-3974` (prompt append; `host_w = &st.host` unless the HIP-only opt-in `SAGUARO_KV_HOST_DMA=1` routes it through DMA — production default is the **kernel** write) | cells `[p0, p0+chunk)` of every QSA layer's host copy | **prefill job thread** (`Prefill::JobQueue::th`, prefill.cpp:1162-1168, 5958), stream `m.cs` |
| `src/prefill/prefill.cpp:2176-2180` (drafter's prompt K/V) | drafter state's host copy `[c0, c0+nb)` | same job thread, `m.cs` |
| `src/core/verify.cpp:1839-1872` (decode windows: `kv_append_q4/q8/step(s)(..., &st.host)`) | every row of the verify window — **including rejected draft rows** (the batched `_steps` variants write all `T` step rows, `step_` rows come from the device) | serve thread **launches**, but the window/commit runs on the verifier's stream and stays in flight across requests (`Verifier::set_commit_async`, verify.cpp:3534-3580: "no wait here - the next window runs on the same stream after it") |
| `src/core/layer.cpp:3175-3188` (`qsa_layer`, the capturable per-token decode path) | this token's host row | decode/verify stream — **this sequence is captured into the window graphs** ("EVERY ENTRY POINT FROM HERE ON IS THE CAPTURABLE ONE"), so the host-pool pointers are **baked into the graph** at capture time |
| `src/core/mtp.cpp:1044-1058` (drafter K/V rows `step + t*4`, `&st_.host`) | the draft layer's host copy rows for the drafted tokens (run-ahead beyond the committed position) | mtp stream `cs` |
| `src/kernels/cuda/kv_stream.cu:320-328` `kv_unstage_to_host` | staging→host, but by `memcpy_async_split` (SDMA, not a shader) — and only in the `SAGUARO_KV_HOST_DMA=1` mode | prefill job thread |

**B. The RoPE re-rotation (YaRN crossing)** — `src/core/layer.cpp:2474-2483`:
`kv_q8_rerotate(st.host...)` / `kv_f16_rerotate(st.host...)` rewrite **every host row `[0, cells)`** of each
state passed (the mapped `tab`/`pthw` scratch is allocated and `cudaFreeHost`ed around it, after per-pass
stream syncs — the scratch itself is safe). Thread: serve thread (`yarn_cross`), stream `cs`. The range is
`cells`, whatever the caller passed — **not clamped to the elastic `backed` run**.

**C. Kernel-written pinned scratch (long-lived, never unregistered while serving)** — safe by lifetime,
listed for completeness: layer-split hand-off buffers + flags (`generate.cpp:10530,10540,10616`, written by
the stage kernels, `cudaHostAlloc` at load only), `res_pairs` table (`generate.cpp:2074-2089` — kernel
**reads** it), native-head doorbells (`native_head.cpp:181-196`, `layer.cpp:3276` `doorbell_free` at teardown
only), remote-expert host stage (`remote_experts.cpp:236-237`), mtp mapped records (`mtp.cpp:110-113`),
verify/dflash2 mapped flags (`verify.cpp:428`, `dflash2.cpp:33`), session `y_miss_host` (`session.cpp:1102`),
expert exchange staging (`expert_source.cpp:4577,4644`), `remote_expert_opt` host sums
(`remote_expert_opt.cu:60`), the HIP kernel-copy path `adapt_copy_h2d` (`generate.cpp:373-391`) and
`copy_i32_from_mapped` (`layer.cpp:3131-3132`) which read registered source ranges during copies.

**D. Kernel-written, reallocated mid-life** — prefill `keep_hash_dev`/`keep_ok_dev` ("a kernel writes them",
`prefill.cpp:1855-1875`) and `grp_host` (`prefill.cpp:1656-1671`: `cudaFreeHost` + fresh `cudaHostAlloc`
whenever the group table grows — the kernel **reads** `grp_dev`; a queued read of a freed `grp_host` is the
same unmapped-access class with `RW:0`).

**E. Host reads of the same ranges** (`RW:0` class, listed so the manager can exclude them): KV-streaming
miss resolve `kv_stream.cu:169-241` (`copy_kernel` reads the host copy on cache miss), `block_hash/match`
kernels (`kv_stream.cu:287-317`), expert-arena PCIe reads through the registered prefix
(`expert_source.cpp` complement, alias `complement_device_`).

### Who unregisters / unmaps those ranges, and from which thread

| range | give-back code | thread | guard |
|---|---|---|---|
| elastic host pieces (pieces mode) | `host_unpin_locked` (`layer.cpp:825-833`) via `qsa_host_trim` (`layer.cpp:1143-1182`) | serve loop (`elastic_idle` `generate.cpp:14929`, eidle/park/turn ticks, pressure ticks) and admit/fit callers (`session_slot_fit`/`session_host_fit`, `session.cpp:215-303`) | `cudaDeviceSynchronize()` on `p.dev` **before** unregistering; then `cudaHostUnregister` + `MADV_DONTNEED` |
| elastic host prefix (prefix mode) | `host_prefix_reregister_locked` (`layer.cpp:865+`): unregisters the **whole** prefix, optionally `MADV_DONTNEED`s the trimmed run, then re-registers — the array has **no GPU mapping for the whole window** | same, via `qsa_host_grow`/`qsa_host_trim` | same device sync; the header comment (`layer.cpp:854-860`) states the ownership rule and that **"nothing here enforces the rule, and the mistake is silent"** |
| grow-step pieces rollback | `layer.cpp:1094-1133` (registers new pieces, unregisters them again on a refused step) | same | new pieces only — no live writer expected there |
| pinned-whole copies | never: `kv_host_alloc` ranges "live as long as the process" (`layer.cpp:599-607`) | — | — |
| expert arena registered prefix | `expert_source.cpp:3627-3653` (give-way unpins it mid-serve, re-registers `:3692-3718`) | serve thread, `park_tick` relief, engine-quiet flags + caller device sync + 250 ms grace | kernels only **read** this range |
| prefill keep slots / grp_host | `prefill.cpp:1656-1670`, release paths | prefill job thread (and whoever calls `relayout`) | stream syncs before relayout (`prefill.cpp:1920` "prefill: relayout: the stream failed") |

### Ranked candidates (mortar: RX 9070 XT, `--kv-resident 32768`, host K/V elastic, KV streaming)

1. **Append kernel writing the elastic host copy while another thread unpins/remaps the same range.** All
   the pieces are in place: (a) the appends run on the **prefill job thread** and on the **verifier's
   async commit** (and inside **captured graphs** with the pool pointers baked in), i.e. on threads other
   than the one running `qsa_host_grow`/`qsa_host_trim`; (b) those give-backs protect themselves with
   `cudaDeviceSynchronize()` **on the give-back thread** — which drains queued work but does **not** stop
   another thread from queueing a new write between the sync and the `cudaHostUnregister`, nor stop a
   **replayed graph** whose host base was latched before a prefix remap (the exact hazard spelled out at
   `layer.cpp:854-860`, unenforced); (c) the timing: 11-29's fault 0.9 s after "memory pressure: ... park
   buffers go back to the OS" (a pressure tick unpinning while the prompt path was next on the host copies —
   the failure surfaced as `prefill: relayout: the stream failed`, `prefill.cpp:1922`, then the Part-1
   zombie), 11-28's right after a turn save + 60,891-token read-back (the maximal unmap/map churn), 12-01's
   right after a 147,004-token turn ends (turn save + park trim + the next read's grow, back to back).
   Confirm on the mortar repro with the now-extended `SAGUARO_DEBUG_VA` log (below): the fault address should
   fall in a `kv host piece/prefix` range whose `unpin` line sits between a `pin` and the fault with a
   request in flight.
2. **Writes past `backed` (spec/MTP/run-ahead).** The append kernels compute the host row from the token
   position (`kv_q8.cu:69-72`, `kv_q4.cu:115,136`, `qsa.cu:138-141`) and write whatever the `step` rows say —
   the batched verify variants write **all T window rows including rejected drafts**
   (`verify.cpp:1839-1848`), the MTP drafter appends rows at `step + t*4` for tokens that may never commit
   (`mtp.cpp:1051-1058`). The fit/grow sites pin by their own rules (`p + T + kSoloPinAhead + 64` for solo,
   `eslot_step` ahead for batch slots, `read_piece_end` for reads); if any window, chain step or held-read
   resume reaches further than the last grow covered, the store lands in the still-mmap'd but **unregistered**
   tail — the identical `MAPPING_ERROR RW:1`. This is the same fault class with a different trigger and is
   **not excluded** by candidate 1's evidence; the repro log distinguishes them (the address sits beyond the
   newest `pin` line's end rather than inside an `unpin`ned range).
3. **YaRN re-rotation over an elastic copy** (`layer.cpp:2474-2475`): rewrites host rows `[0, cells)` with no
   clamp to `backed` and no `g_host_mu`; a trimmed copy plus a YaRN crossing gives the same fault, and big
   contexts (147K, 60K) are exactly where the crossing happens. Narrower than 1/2 (serve-thread-only, synced
   per pass), but the only *bulk* re-writer.
4. **Prefill keep-slot / `grp_host` reallocation** (`prefill.cpp:1855-1875, 1656-1671`): kernel-written /
   kernel-read pinned buffers freed and reallocated when the layout grows between requests — small,
   load-time-ish, `keep_ok`/`keep_hash` writes are `RW:1` but only 4-8 bytes/layer.
5. **Expert-arena give-way** (`expert_source.cpp:3627`): unregisters a GPU-mapped host range mid-serve, but
   the kernels only read that arena (`RW:0` against the observed `RW:1`), and the path is idle-guarded.

Not found: an "indexer host spill" as its own writer — the indexer's pooled keys live in VRAM
(`st.idx_pooled`); the only host-touching indexer code is `idx_pooled_rerotate` (VRAM rows,
`layer.cpp:2482`). The indexer's host exposure is the same `st.host` epilogues above.

### Manager addendum — how each engine hands host memory to kernels on HIP

- **QFN** (`engines/qfn`): pieces mode requires the alias to *be* the host address
  (`probe_registered_page_address`, `layer.cpp:698-712`; a piece whose alias differs is unregistered again at
  `:1091`), so kernels get the **host pointer** for pieces; prefix mode and the pinned-whole copies give the
  kernels the **`cudaHostGetDevicePointer` alias** (`host_apply` stores `d`; the whole-copy carve is a
  `Cursor` over `d`, `layer.cpp:2792-2815`). Registrations use `cudaHostRegister(Portable|Mapped)` —
  `strata_hip.h` forces `hipHostMallocCoherent` only for *allocations* (its `strata_host_alloc`), never for
  `cudaHostRegister` ranges, so elastic pieces/prefixes are the default (coarse-grained) mapping on ROCm.
  The ranges **are unregistered mid-serve** (grow/trim/give-way) — protection is a convention plus a
  device-sync on the thread doing the unregister, which is exactly what the P125z class breaks.
- **Inkling 2** (`src/ik2/ik2_main.cu`, mortar batch 12): KV-streaming host halves are
  `cudaHostAlloc(Mapped|Portable)` and the kernels get the **`cudaHostGetDevicePointer` alias**
  (`:8503-8506` Q4, `:8514-8523` fp16/fp8: `Vi.kc = dk`); expert-weight blocks are
  `cudaHostRegister(Portable [| Mapped only with g_off_want])` (`:8828`, `:9411`) and are read by the kernels
  through the host address (ROCm flat VA). Lifetime: **every registration lives to teardown** (`~Pinned`
  `:914-928`, `cudaFreeHost` at unload) — when an Inkling kernel runs, its host ranges are still mapped. So
  Inkling's same-signature fault cannot be "unregistered while writing" unless a teardown raced a kernel;
  the likelier shared root is the **second** pattern above — a row written past the mapped extent (its
  swing-visit/staging indexing is position-driven the same way) — or a kernel reaching a range registered
  `Portable` **without** `Mapped` (`:8828` with `g_off_want` off) where the driver mapping for such ranges
  does not cover kernel writes on ROCm. Both engines pass raw addresses with no per-launch mapping check.
- **One shared helper?** Yes — recommend a single tiny `host_range` utility shared by both trees (follow-up
  card, not squeezed into this one): allocate-or-register with explicit flags (and Coherent forced on HIP
  for *registrations* too, where the engine spins or writes), always hand the kernels the helper's stored
  device pointer, register each range in a small table (`base, size, dptr, owner, epoch` — which doubles as
  the `SAGUARO_DEBUG_VA` feed), and make unregistration require an explicit "no launch may be in flight"
  token: per-stream event record + wait recorded **by the launcher side** (the graph-capture case needs the
  epoch check at replay or an un-capture/re-capture on remap), replacing "device-sync on the unregistering
  thread and hope no other thread queues after it" (`layer.cpp:854-860`'s unenforced rule, `p125y`'s grace
  window). Both engines' faults are the same structure; a helper is the only place the rule stops being a
  comment.

### Debug-logging change (in this card)

`SAGUARO_DEBUG_VA` pin lines for the host copies now carry the device alias: `va_log_ptr` prints
`... [base, +size) d=[dptr, +size) what` when they differ (`engines/qfn/include/strata/core/va_debug.hpp`);
applied to the prefix pin (`layer.cpp:910`), the walk-down retry pin (`:966`, which logged nothing before —
the fallback remap is exactly when an alias changes), the prefix unpin (`:875`, names the alias it gave
back) and the pinned-whole pin (`:2798`, `h` + `d`). Pieces-mode lines stay single-address: `d == base` is
that mode's requirement. The mortar repro can now map either reported fault address (`0x00007f1b90401000`
class) to a logged `kv host piece/prefix` range and its pin/unpin history, and the Part-1 FATAL line names
the call that surfaced the fault.

## Checks run (one module at a time, per the card)

- `bash tools/qfn/build.sh scratch/p125z-build` with `QFN_GGML_DIR=$PWD/scratch/llama-cpp` (llama.cpp pinned
  to `3cf03257f` as the card expects; `third_party/llama.cpp` is absent from this worktree) —
  **`QFN BUILD OK 7feb95cf6 -> scratch/p125z-build`** (strata, strata_kq, strata_kq_tab; sm_75; before the
  Part-2 logging edit; re-ran `ninja strata` after it: relink OK, no new warnings). Note: the tree at
  `7feb95cf6` **plus this branch's commits** was compiled; `saguaro-qfn` produced.
- `ctest --test-dir scratch/p125z-build -R '^device_error_test$'` → **Passed** (no GPU used — the test calls
  no runtime API).
- HIP syntax check: **could not run here** — no ROCm install on this host (neither `hipcc` nor
  `tools/hip_syntax_check.py --rocm`; `SAGUARO_HIP_SYNTAX_ROCM` unset; `engines/qfn`'s HIP tree is covered
  by neither script). Mechanical substitute: every CUDA symbol this card introduced (`cudaPeekAtLastError`,
  `cudaGetErrorString/Name`, `cudaError_t/Success/MemoryAllocation/NotReady`) is in `strata_hip.h`'s mapping
  list, and the classifier/test use numeric codes rather than CUDA-only enum names — the HIP build
  (`tools/qfn/build_hip.sh`, TESTS=1 builds `device_error_test` too; CI job `qfn-hip-compile`) is the
  follow-up proof on a ROCm runner.

## Open questions

1. Which mode mortar actually runs (pieces vs prefix) decides which Part-2 line to instrument first —
   `host_elastic_on()` logs one of the two P124e lines at load; the repro's log should be kept.
2. Exact code values 716/717/718 are CUDA 13's (`MisalignedAddress`/`InvalidAddressSpace`/`InvalidPc` —
   probe compiled against this toolkit, `scratch/p125z_err_probe.cpp`). HIP mirrors the 700-719 numbers, but
   no ROCm headers were available here to diff the tails — if ROCm assigns 716-718 differently, the
   classifier treats those numbers as sticky, a false-positive risk only for codes ROCm emits with other
   meanings in that range (worth one look on the HIP runner).
3. The graph-baked host pointers (candidate 1c): does `--capture`/window-graph replay survive an elastic
   grow between capture and replay today? If the graphs are re-captured per layout step, the baked-pointer
   half of candidate 1 shrinks; a mortar run with `SAGUARO_DEBUG_VA=1` + a YaRN-crossing long conversation
   separates candidates 1/2/3 in one repro.
4. The report cannot prove which of candidates 1-3 fired on the box — the engine was restarted before a core
   dump/VA log existed. The plan is: ship Part 1 + the `d=` logging, reproduce with `SAGUARO_DEBUG_VA=1`, and
   map the fault address (host base **or** `d=[...]`) to its pin/unpin history; the FATAL line then names the
   surfacing call instead of "no VRAM is left".
5. Part-1 exits the whole engine on a sticky fault even when other CUDA contexts (a healthy second card)
   might survive; with conversations on disk and restart costing a reload, the trade was taken deliberately —
   flag if the manager wants per-context containment instead.
