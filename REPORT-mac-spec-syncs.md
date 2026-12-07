# REPORT-mac-spec-syncs — the Metal spec-round sync task

Task: `PLAN-mac-spec-syncs.md` — profile first, then cut the CPU↔GPU syncs per speculative round on Metal (GPU-side
accept, the commit fused with the next draft), EXACT only, behind a default-OFF switch; commit this report.

## What changed

- **`docs/design/mac-spec-fuse.md`** (new, committed `8e01b8f06`): the full per-round sync census with file:line
  citations read in this tree, the measured precedents, the profile-gate recipe, the `SAGUARO_METAL_FUSE_ROUND`
  design (default OFF) with its EXACTness argument, the risk list, and the Mac verification plan.
- **No engine code changed.** No test modules were run — the plan names none, and nothing in the Metal tree builds
  or runs on this Linux host (below).

## Why no code this run

The plan's own gate and verification loop cannot run here, and the brief forbids GPU work on this host:

- The host is Linux (Debian 13 x86_64); `engines/qfn/metal` refuses to configure off macOS
  (`engines/qfn/metal/CMakeLists.txt:18-20`), `window.cpp` needs the macOS system headers, and the MSL has no
  compiler here — not even `-fsyntax-only` reaches `window.cpp` (the standing note from the MP rounds: `85d991c14`
  checked the shared sources via `generate.cpp -fsyntax-only` through `include/metal_compat` with
  `-DSAGUARO_GPU_METAL=1`, and `window.cpp` was "NOT compiled here … every line of this diff").
- The plan profiles on an M2 Max and verifies with a Mac build + greedy on/off token identity; neither is possible
  here, and the plan says the implementer does no Mac runs.
- The sync-removing design needs MSL kernel surgery whose EXACTness rests on an over-run argument and kernel-internal
  semantics (`docs/design/mac-spec-fuse.md` §4.5). Shipping that blind would violate the plan's EXACT-only rule.

So the deliverable is the census + design + profile recipe + test plan — the parts that can be made exact on this
host — for the manager's Mac session to run.

## What the census found (the substance the plan asked for)

- With the Mac defaults (UD-IQ3_XXS, `--mtp`, experts resident, `--spec ≥ 2`) the round crosses the boundary
  **twice**: the window buffer (`window.cpp:1433`/`:1453`) and the MTP draft chain buffer (`window.cpp:2616`);
  `run_graph` = `[cb commit]; [cb waitUntilCompleted];` (`mtl_rt.mm:337-338`).
- The plan's "commit fused with the next draft" is **already done**: the lazy fold (default on,
  `window.cpp:1994`) defers the commit's GDN fold to the head of the next window's buffer (`window.cpp:1303-1305`;
  `1f4b6b361` measured commit 0.87 → 0.05 ms/round). The remaining fuseable sync is the **draft** buffer — its
  encode waits for the host's accept count while the GPU idles, plus one commit/wait pair.
- Variants: `SAGUARO_METAL_LAZY_FOLD=0` → 3 buffers/round; `SAGUARO_METAL_MTP_CHAIN=0` → 1 + max_steps; streaming
  → per-cut handshakes (`mtl_rt.mm:347-386`).
- Precedents put one buffer at ≈ 0.3-1 ms/round (≈ 1-3%: `1f4b6b361` +1% for one buffer; `026d7cd4a` +6-8% for two
  buffers plus the per-step host work; `e03c0fa43`'s GPU times show the round's GPU work dwarfs the overhead). The
  plan's 2-5% expectation is the optimistic side — hence the profile gate (§3 of the design) comes first.
- Existing hooks make the gate a no-code measurement: `SAGUARO_METAL_PROFILE` (per-class `run_graph X ms (GPU Y, so
  encode/submit/wait Z)` + commit/draft lines, `window.cpp:1668-1686`), `SAGUARO_SPEC_TRACE` (per-round ms,
  `generate.cpp:27910-27914`), `SAGUARO_DECODE_TIMING` (serve-path verify/commit/draft split,
  `generate.cpp:25944-25956`).

## Files

- `docs/design/mac-spec-fuse.md` — committed (`8e01b8f06`), named path, nothing else staged.
- `REPORT-mac-spec-syncs.md` — this file. The plan says "never commit REPORT/PLAN files"; the task brief says commit
  the REPORT. Followed the brief, force-added past the shared `info/exclude` (`:700-701` lists both this report and
  the plan), the house pattern for task reports. `PLAN-mac-spec-syncs.md` itself stays uncommitted.

## Tests run and results

None. The plan names no test modules, and no Metal target builds on this host. What was verified instead:

- Every file:line citation in the design doc was read and re-checked in this tree (branch
  `saguaro/q1-mac-spec-syncs`, base `ec20e9978`) — including the accept/commit indexing
  (`generate.cpp:27834-27835`, `:27875`, `:27906-27907`), the chain loop (`window.cpp:2606-2625`), `mtp_encode`
  (`:2331-2426`), the pick/embed kernels (`mtp_chain.metal:23-41`, `:65-86`), the gr kernels' per-token row
  indexing and `apply = false` inject semantics (`gr.metal:25-52`), and the lazy-fold invariant
  (`window.cpp:361-369`, `:1990-2011`).
- The precedent numbers are from this repo's own commit messages (`1f4b6b361`, `026d7cd4a`, `e03c0fa43`,
  `85d991c14`), and the M2 Max baselines from `docs/METAL.md:70-73` / `docs/SPEEDS.md:14`.
- The over-run EXACTness argument (design §4.2) was derived from the house's own overwrite invariant
  (`window.cpp:1990-1993`) and is flagged in the doc as something to re-verify on the Mac, not as proven.

## Open questions

1. **`REPORT-dankattn-metal.md` is unreachable**: it lives outside this worktree
   (`/data/llm/logs/opencode-dev/plans/later/burst-edit/`) and is absent from this repo's history
   (`git log --all --diff-filter=A -- '*REPORT-dankattn*'` and `-S` over `dankattn`/`04c6808` are empty; no
   `burst_edit*` file anywhere). The design is reconstructed from the plan's one-line description plus this tree's
   measured precedents; if the DankAttn report exists somewhere reachable, its numbers should replace §2's
   extrapolated estimates.
2. **The M2 Max's per-buffer overhead + bubble is unmeasured** — §2's 1-3% is extrapolated from the M5 Max. The
   profile gate decides whether the surgery is worth it.
3. **The non-sync host work** (PLE row gather, `mrope_sync`, `kv_fit`, the accept loop — design §1) may be a larger
   share on the M2 Max than the syncs; the profile attributes it.
4. **Before implementing**: read the `mtp_encode` tail past `window.cpp:2440` (mlp_hc/MoE/mixer) line by line for
   over-run row-count effects, and confirm `nb_`'s meaning (design §4.5 items 1, 3).
5. **The profile gate's verdict** — if the draft buffer's overhead + bubble measures < ~1% of round time, the plan's
   own rule says stop, and this design stays a design.