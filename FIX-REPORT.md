# FIX-REPORT-glm-kvwindow-144

The review's verdict is FIX-FIRST (`REVIEW-RESULT.md`): two FIX-FIRST grounds (FF-1, FF-2), one MEDIUM (M-1),
two LOW (L-1, L-2) and one process note for the manager (P-1, no verdict weight). All five code/doc findings are
fixed, each in its own commit on the local branch; nothing is pushed. No card, no model start: every check below
is a build, a compile or a CPU-only test.

## Finding → change

### FF-1 — unit 5's prompt path read host-tier positions wrong. FIXED (`1171a22a52`, step 4)

`prefill_begin` captured the windowed `V.dsa_lat` into the prompt path's View with no host tier beside it, so a
prompt position below the split read (and wrote) before the layer's window region — wrong data, and for run 0 out
of bounds. The fix:

- `PrefillState::View` carries the host tier's per-layer run (`dsa_lat_host`) and the split, captured with the
  rest of the layout (`src/core/glm_prefill.cu`).
- `glm_batch.cu`'s `lat_base` picks the base per cell exactly as `glm_fast.cu`'s does, and every latent site goes
  through it: the ten prompt attention kernels (F32 16-head, tiled F32, the tensor-core tc / tc2 / tc_reg / mma /
  v70 ones, the HIP wmma / wmma2 / mfma twins) read a cell's row from either tier.
- `dsa_prep` writes a position below the split to the host's pinned region (`win_host` / `win_split` on
  `DsaPrepArgs`). The write is a device write to the host tier — the same device-reachability assumption as step
  3's in-place read, now reads and writes alike (REPORT card invariant 4).
- `mla_attn` / `mla_attn_f16q` / `mla_attn_wmma2` take the pair as trailing arguments defaulted to null / 0, so
  every pre-window caller compiles to the bits it did; `mla_decode_v70` keeps its defaults (the decode's
  `mla_split_attend` already refuses it under the window). The NextN block's caches are the drafter part's (VRAM
  whole, never windowed) and stay untouched.

The review's L-1 point — the prompt path's `kv_host` / `kv_stage` branch is dead on the host path, so a two-base
read has no stage to fall back on — is why this fix reads and writes the host tier **in place** (as the decode
half does), with no staging copy: a 1M-context host tier is too big to stage. The dead branch is untouched.

The review's aggravating factor — `caps.kv_host_tier` now makes GLM eligible for the host's auto-window
(`host_main.cpp:611-640`) — is covered: the prompt path is now correct under an auto-enabled window, and the
REPORT's card invariants name one run to see the auto-window engage and the load line announce it.

### FF-2 — unit 7, reads beside answers, not started. FIXED (`3c26585105`, step 5)

`Model::reads_beside` / `read_begin` / `read_landed` / `read_finish` (`models/glm/glm_model.cpp`), porting the
family shapes the review quoted (glimmer `glm_model.cpp:2703` / `:2840`, qfn `qfn_host_engine.cpp:233`):

- The read runs through `prefill_begin`'s background on a thread of its own while the steps go on — the View
  keeps the read's layout apart and the plan lock the pool's staging, as the old program's Reader has always
  done.
- `read_finish` joins the read, settles the steps under way (`host_quiet` — the lent tail goes back with nothing
  in flight), finishes the prompt path (`prefill_finish`), and takes the chunk's last token — whose logits the
  prompt path leaves — through the step with the row re-bound at the position the read left it at.
- The entanglement the review named (the row's position mark, when the read ran beside steps so the bound row
  `state_` may be another conversation's by the read's end) is resolved by the engine's new `host_read_end`
  (`src/core/glm_host.cu`): the mark goes to the regions the read was bound with, at the position
  `prefill_finish` left; a failed read's states stand anywhere (`-1`), as `host_unbind` does; another
  conversation's bookkeeping is left to its own `host_unbind`.
- A chunk the prompt path takes not (a few tokens) is read here and now, as `prefill()` reads it, and ends no
  answer. The kv_stream entanglement is gone: unit 5's window replaces kv_stream on this path, and the read sits
  on the prompt path's View, not on the kv_stream mechanism.

### M-1 — the engine host-path arithmetic had no test. FIXED (`90443b3e6f`, step 6)

The arithmetic the change turns on — `row_regions`' bounds, `host_open`'s `-split` offsets, `lat_base`'s base
choice — now lives in one place, `include/saguaro/core/glm_kv_window.hpp`: `window_why` (the bounds
`row_regions` and `host_open` check, the reason with the numbers), `window_card_run` / `window_host_run` (the
per-layer offsets), `window_tier` / `window_cell` (where a position's row lives), `window_base` (`lat_base`'s
base choice — `glm_fast.cu`'s and `glm_batch.cu`'s `lat_base` both delegate to it, one description for the
decode's and the prompt path's reads). `row_regions` and `host_open` hold to `window_why` (their checks and
messages preserved). `glm_kvwindow_test` grew the window-layout section: a windowed view per validation branch
(negative split, not `Tier::both`, host tier short of the split, no host region, no VRAM window, past the
indexer, split 0's differing caches, and the two that hold), the `-split` offsets re-derived per layer and per
position, the base choice at the split's edges — 219 checks, 0 failed, all on the CPU. The kernel reads
themselves stay card-side (the REPORT's invariants); this is the CPU-testable half of the change's centre. The
fail-without-change proof for the declaration (step 1's eight checks) still stands; the layout section tests the
new header, which the old tree does not have.

### L-1 — the report's mechanism sentence was wrong. FIXED (`8ac86ea263`, step 8)

The sentence ("With the window on, `refused_switch()` rejects `SAGUARO_GLM_KV_RESIDENT`, so `kv_ == nullptr`")
described the state before FF-1 and is gone with the "Not done" item it sat in: the REPORT's "Not done" is
rewritten to what remains (the card-side invariants and the host tier's device-reachability), and the prompt
path's state is described where it belongs — done, in place of the old deferral. The review's point that the
rejection is unconditional (window on or off) is now moot for the report: the prompt path crosses the split
through the View's host-tier pair, not through `kv_`.

### L-2 — the family's tests left their /tmp folder behind if they threw. FIXED (`90443b3e6f` + `958cbea789`, steps 6-7)

All three of the family's tests now take their made-up `/tmp` folder down on every way out — an RAII guard whose
destructor runs on a throw too (`ref/RULES.md` 12-28: every folder and file a test makes in `/tmp`, also when the
test fails). `glm_kvwindow_test`'s guard landed with step 6; `glm_host_pack_test`'s and `glm_draft_test`'s with
step 7. Both still pass (78/0, 38/0) and leave no folder in `TMPDIR`.

### P-1 — report files committed while RULES (12-28) says they never are. NOT CHANGED — the manager's.

No action taken, as the note says it carries no verdict weight and the decision is the manager's. What I did,
and why:

- `REVIEW-RESULT.md` is left **uncommitted** in the worktree, exactly as the review left it.
- `REPORT-glm-kvwindow-144.md` was already committed on the branch (`ebf6b25c74`, before the 12-28 line's reach
  could be settled); I updated it (step 8) because the plan requires an honest done/not-done REPORT and L-1
  asked for the sentence fix. It stays committed; the manager may drop it before pushing.
- This `FIX-REPORT.md` is committed because the instruction to write it says to commit it — the manager may drop
  it before pushing, same as the others.

## Verification run here (no GPU, no model start)

- **CUDA** (nvcc 13.1, `CMAKE_CUDA_ARCHITECTURES=90`, `-j 6`, `nice -n 10`): every changed target compiles
  clean — `maya_kernels`, `maya_engine`, `maya_prefill`, `glm_model`, `glm_kv_stream_parity` (the last calls
  `gf::mla` / `gb::mla_attn*` at the defaults, so every pre-window caller still compiles) — and `saguaro-model`
  and the old program's `saguaro-glm` link clean on top. The only warnings are pre-existing ones (`glm_fast.cu`
  :126/:765-769/:6872-6873, `glm_fast_path.cu`:6284/:11374), none in a changed region.
- **HIP** (gfx1201): one configure through `tools/hip_syntax_check.py` (rocm-7.1-syntax + llama.cpp-3cf03257),
  then `-fsyntax-only` through each changed file's own `compile_commands.json` entry (`scratch/hip_check_changed.py`,
  its changed set updated to this round's files): **8 of 8 clean** — the seven `.cu` (`glm_fast`, `glm_batch`,
  `glm_host`, `glm_prefill`, `glm_rows`, `glm_window`, `glm_fast_path`) plus `models/glm/glm_model.cpp`. The new
  header has no HIP part of its own and rides along in the `.cu` entries. The full 737-file sweep is the
  integration's to run once, as the instruction says.
- **CPU** (one module at a time, `TMPDIR` inside the worktree): `glm_kvwindow_test` 219 checks / 0 failed,
  `glm_host_pack_test` 78/0, `glm_spec_test` ok, `glm_draft_test` 38/0, `glm_mem_route_test` ok — no folder left
  in `TMPDIR`.
- **Feature OFF**: every new kernel argument is a trailing default `nullptr` / `0`; `window_base` returns `lat`
  whenever `split == 0` or `lat_host == nullptr`; `row_regions` enforces `lat_cells == cells` at split 0, so
  `host_open`'s offset reduces to the pre-window run stride. Byte-identical to the base on every path.

## GPU tests left to the manager (none run here — no GPU)

The REPORT's seven card invariants with its exact commands (`REPORT-glm-kvwindow-144.md`, "Exact card test
commands"), in short:

1. `glm_kv_stream_parity --selftest` passes with the window on.
2. Greedy KL across the split: window on (say `--kv-window 32768`, a prompt long enough to push positions below
   the split) vs `saguaro-glm` at the same seed — identical token streams, then the usual greedy-KL discipline.
3. A slide / grow drops the captured graphs: a chat parked mid-answer across a window slide resumes without a
   graph replay error.
4. **The Store's host tier is device-reachable for reads and writes** — `alloc_pinned` is `cudaHostAllocDefault`
   (unmapped); whether a kernel can read those rows device-side (zero-copy, as mm3 does) **and write them**
   (`dsa_prep`'s writes below the split) is the one design assumption not yet proven — the first thing to check;
   if it cannot, the in-place reads and writes of steps 3-4 must become copies into VRAM.
5. The prompt path within the window (a prompt ≤ window − span cells) with the window on, end to end.
6. A prompt **past** the window size (FF-1's path): same greedy-KL discipline as 2, prompt longer than the
   window, so positions below the split are read from the host tier and written there.
7. A read beside answers (FF-2's path): a chunk read while steps go on lands the same tokens as the same read
   with no steps beside it, and a cancelled read ends at its end.
8. One run on a card where the experts need the room, to see the host's auto-window engage for GLM (now eligible
   through `caps.kv_host_tier`) and the load line announce it.

## Commits (local branch, nothing pushed)

| commit | step | finding |
|--------|------|---------|
| `5934d1d59b` | 1 | unit 5's declaration (before the review) |
| `a06e4d213f` | 2 | unit 5's engine host path (before the review) |
| `f3b257d290` | 3 | unit 5's decode-side reads (before the review) |
| `ebf6b25c74` | — | doc state and report (before the review) |
| `1171a22a52` | 4 | FF-1 — the prompt path |
| `3c26585105` | 5 | FF-2 — unit 7, reads beside answers |
| `90443b3e6f` | 6 | M-1 (+ L-2 for `glm_kvwindow_test`) — the window's layout under a CPU test |
| `958cbea789` | 7 | L-2 — the family's other two tests take their /tmp folder's guard |
| `8ac86ea263` | 8 | L-1 (+ doc state) — the report and `GLM-ON-HOST.md` up to the fix round |
| *(this)* | — | FIX-REPORT.md |