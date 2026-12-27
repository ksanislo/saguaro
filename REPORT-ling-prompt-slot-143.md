# REPORT-ling-prompt-slot-143 - a slot with prompt data must never be used as an expert

Base: saguaro/q1-merge-142d. CPU only. ref/RULES.md binds. Fault found porting Ling
(ref/FAULT.txt:51-55; whole report /data/llm/saguaro-q1-ling-host-143/REPORT-ling-host-143.md,
not read here - outside the worktree).

## Step 1 - the fault in the code as released, and who can meet it

All line numbers below are the released tree (git HEAD, 9980a39d36), src/ling/ling_model.cu.

### The fault, proved in three places

The pattern: the prompt path borrows a layer's resident expert VRAM (the pool tail) for its own
buffers, and a restore after it reads the experts back from their RAM/SSD copy. The released code
enters the slot as an expert BEFORE the read and lets a failed read pass in silence, so the slot
stays marked resident while it holds the prompt's (or the picture's) bytes - and later answers
compute with them.

1. **The prefill borrowed-tail restore** (ling_model.cu:5633-5698, "Restore the 1-2 borrowed tail
   layers"). The borrow itself: :5078 (`!elastic_kv_ && ... && (any_offloaded || ngpu >= 2) &&
   n > P && prefill_block_ > P`), the borrowed layers' slot region crossing the cut :5121-5124, the
   macro buffers (x/cur/moe/ids/w/tok/row_of - prompt rows) carved over the pool tail :5126-5139.
   The restore: :5666-5667 sets `l.h_slot[e] = sl; l.h_owner[sl] = e` per slot BEFORE the read;
   :5673 `if (read_expert_blob(l, e, tmp.data()))` - a failed drive read copies nothing and reports
   nothing; :5685-5690 upload the slot/owner/score maps to the card. The failed slot is resident in
   `fl.slot` over macro-buffer bytes. Decode's fetch resolves the expert through `fl.slot`, computes
   from `fl.vram` - the prompt's rows - and the answer is wrong, said nowhere.
2. **encode_image's restore** (ling_model.cu:6613-6636, "Restore every borrowed resident expert
   slot from host_blobs before any subsequent prefill/decode"). The vision tower's room is the lent
   pool tail (:6585-6608); the restore at :6626 skips the copy on a failed read and reports nothing.
   vlend/encode never touch `h_slot`, so the slot stays resident over the picture's bytes.
3. **vreclaim** (ling_model.cu:6678-6706, the serve VRECLAIM contract): the same at :6693 - a failed
   read passes in silence; the call still returns true ("VRECLAIMED").

The silent window needs the SSD tier: a layer with `host_blobs` restores by memcpy, which cannot
fail; `read_expert_blob` (ling_model.cu:3135-3149) fails only for an `ssd_backed` layer with no RAM
copy (:3142). ref/FAULT.txt:52-55 names the same three ("`encode` and `vreclaim` keep the entry in
the same way").

What is already right in the released code, for contrast: the prefill's own staging read throws
("prefill SSD expert read failed", :4542) and the CPU lane's throws ("SSD expert read failed",
:3193) - a failed read ends the request wherever the engine can say so; the elastic give-way
(`pool_give_gpu`, :660-670) moves the slot tables at give time, never restores after; the decode
promotion (:3662-3717) reads host RAM only.

### Who can meet it

The elastic cache is off (ling_model.cu:1354-1384, the gate):

- `SAGUARO_LING_ELASTIC_KV=0` (the env, read at :1358); or
- the card is an APU (integrated - "an APU's VRAM is RAM", :1370-1380); or
- the driver has no virtual-memory management - CUDA's, or ROCm's on a HIP build without
  `hipMemCreate`/`hipMemMap` (:1375-1379); or the device properties fail (:1363-1367).

**The setup never switches it off**: setup.py has no elastic mention at all, and saguaro.py's ling
setup only mirrors APU-ness into the fit verdict (`kv_elastic = not any(g.get("unified_memory") ...)`,
saguaro.py:16699) - it never sets the env. An elastic-off run is therefore the user's own env, or
the gate's own refusal on APU / VMM-less hardware. `--parallel` refuses to start with the cache off
(:1416-1419), so every run that can meet the fault is a solo run.

The experts on the drive (the SSD tier, ling_model.cu:2129-2148): a layer's expert blob goes to RAM
while the budget (available RAM - 8 GiB, capped by `--ram-cap-gib`) holds it; past the budget the
layer is `ssd_backed` with `host_blobs == nullptr` (:2143-2148) - little RAM or a RAM cap, per layer
in file-offset order, so a mixed RAM/SSD placement is normal.

The borrow (site 1) additionally needs: elastic off, a prompt longer than the prefill block
(`n > P`, `prefill_block_ > P`, :5078), and either a RAM-offloaded layer somewhere (`any_offloaded`,
:5051-5057) or 2+ GPUs (:5078); the borrowed layer that corrupts must be the SSD-backed kind
(:5639 admits `host_blobs || ssd_backed`; only the SSD kind can fail a read). Sites 2-3 additionally
need a vision tower and a picture request that lends the pool tail (VLEND/encode). Under the model
host nothing is borrowed, so it does not occur there (ref/FAULT.txt:55).

A read error at the tail restore is the last condition: a transient drive read failure (`read_span`
false, :3144-3146) - rare, which is why it survived to a port report instead of a soak.

## Step 2 - the fix

A slot counts as an expert only after its bytes were read; a failed read ends the request with a
clear error, the slot stays free and is read again later. (Reason written, nobody reads questions:
the plan names this rule, and it is the rule the references already keep - DS4's `borrow_end_core`
sends a failed read's expert to the CPU lane with its table entry zeroed, src/ds4/ds4_model.cu:24684-
24730 ("a read that fails: the CPU lane takes it - the file has it"); QFN's `read_failure_fatal`
ends a refused read's request with the error and keeps the engine up,
engines/qfn/include/saguaro_qfn/core/read_backing.hpp:93-99. Ling had neither: it marked first and
said nothing.)

- New src/ling/ling_slot_restore.hpp - the bookkeeping as one pure function (CPU only, the
  ds4_borrow.hpp pattern): `restore()` decides each slot's map entry after its `read` callback
  returns true; a failed read leaves `slot[e] = -1` and `out_owner[sl] = -1` - free, never resident
  over stale bytes - and the run decides every slot of the layer before the caller acts on the
  result, so no layer is left half-restored.
- The three sites call it with their own read (host copy or `read_expert_blob`) and put (the H2D
  copy) callbacks; the happy path issues the same copies in the same order and decides the same maps
  - bit-identical where no read fails, which is every read that succeeds.
- Site 1 (the prefill tail): the maps go up as before, then the request ends with
  "ling prefill: layer N expert M read failed at the tail restore - the slot stays free; the next
  request reads the expert again". The free slot is a miss the next request's staging/CPU lane reads
  from the drive again (those paths throw on their own failure, :4542/:3193).
- Sites 2-3 (encode_image / vreclaim): a failed layer's maps are updated (the host map follows the
  device's owner read, the freed slot marked in both, both uploaded) and the call ends with the
  error - `encode_image` returns false, `vreclaim` returns false (the serve loop already prints
  "ERR <what>" for both, ling_main.cu:2129-2138); the slots stay free for the next request's misses.
  When the picture's own encode also failed, its error stays first and the read failure is said
  beside it.

No switch: this is a failure-path correctness fix - the success path is bit-identical, there is
nothing to measure, and a switch that turned the fix off would re-enable silent wrong answers
(RULES' switch rule is for changes that alter the measured path).

## Step 3 - the same pattern in the other engines: each place, each verdict

The pattern to look for: resident expert VRAM lent to the prompt path, then restored after it, with
a failed read leaving the slot marked. Each engine that lends expert slots to a prompt, its places,
and what its code does with a failed read:

- **src/ds4** - `Chunk::borrow` (ds4_borrow.hpp; ds4_model.cu's borrow_begin/borrow_end). The
  restore `borrow_end_core` (ds4_model.cu:24463-24775): a file read that fails marks the expert
  bad (:24689), its slot goes to the CPU lane - `l.slot[e] = -1`, the host copy named (:24719-24723)
  - and every member's device table entry is zeroed (:24724-24730, "the device's table may still
  name the slot"); a copy or table failure is `lend_broken`, sticky, "no further request runs"
  (:24768-24773); the held-read path fails the same way (:24446-24450). DS4_CHECK_LEND (:24603)
  verifies the read-back against the file on a card run. **Proved safe - not changed.**
- **src/hy4** - HY4_LEND (hy4_model.cu:8649-8718): the lent experts live in arena records behind
  the lend table; a forward over W tokens takes EVERY lent expert out of the slot maps before the
  prompt carves over the records (:8656-8659), and after it the refill copies the experts back from
  the model file - a failed copy re-queues the item and never publishes it (the maps move only with
  a successful copy, :8958-8976 and :9019-9032; SAGUARO_HY4_LEND_FAULT tests exactly this). The
  picture's lend evicts from the maps first (:5164-5168). **Proved safe - not changed.**
- **src/ik2** - the expert-pool `lend()` (ik2_main.cu:1984-1998): "the experts in them are dropped"
  - every lent slot leaves the index (`loc[owner] = -1, owner = -1`) at lend time; `give_back()`
  (:2000-2004) only rebuilds the free list. There is no restore read, so no failed-read window.
  **Proved safe - not changed.**
- **src/mm3** - vision's lender (mm3_model.cu:3740-3757, wired at :2801-2802): the picture borrows
  the staging slots and `drop_slots` drops their experts afterwards - "staged or promoted again as
  the forwards after it ask". Drop, never restore. **Proved safe - not changed.**
- **GLM (src/core)** - `lend_tail`/`lend_slots` (glm_prefill.cu:1915-2122): at lend time each lent
  slot's expert moves over a colder main-slot resident (a device copy) or is parked to the RAM tier,
  the slot becomes kLent, and any copy failure returns false at once (the lending did not happen,
  :2082-2085/:2098/:2114); `vision_reclaim` (:1881-1911) frees the slots - "the decode's misses
  refill them" (:1903-1905). No restore-after-overwrite. **Proved safe - not changed.**

Every other engine either frees the slot before the prompt writes over it (ik2, mm3, GLM, hy4's
evict) or keeps a failure path that unmarks the slot and ends or degrades the request loudly (ds4).
Ling's three sites were the only proved ones - they are the only ones fixed (step 2).

## Step 4 - the test

tests/ling_unit_test.cpp part 16, `test_slot_restore_fake_file` - a fake file whose read fails once
(the module's convention: the repo's CPU tests for GPU-internal rules live in ling_unit_test, as
ds4_borrow.hpp's do in ds4_pool_test.cpp). It runs the production `ling::slot_restore::restore`
over fake slot bytes that hold the prompt's rows (0xAA):

- the failed read's slot stays free (`slot[e] == -1`, `out_owner[sl] == -1`), the failure is
  reported with its slot and expert, nothing is copied for it, and the slots after it are still
  decided;
- the released bookkeeping, simulated on the same fake (mark first, read after), leaves the failed
  slot RESIDENT over the prompt's rows - the defect, pinned as the contrast the fixed rule must
  differ from (`old_slot[1] == 1`, `old_slot[1] != slot[1]`);
- the re-read ("the next request reads it again") on a healthy fake decides every slot and puts the
  expert's bytes into the slot;
- an owner the lend never touched (-1) is skipped, never read, never marked;
- a slot below the lent run (`from`) is untouched.

Without the fix the module does not carry the rule at all (the header is the fix; against the
released tree the test's subject does not exist and the old behaviour is what part 16's contrast
pins as wrong). Run: `ALL ling_unit_test PASSED`, rc 0 - both from the direct g++ build and from
the cmake-built `scratch/cuda-build/ling_unit_test`.

## Verification (CPU only - no card was touched)

- CUDA: `cmake -S . -B scratch/cuda-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_GGML_DIR=<the pinned llama.cpp>`,
  then `--target saguaro-ling ling_unit_test -j 6`: rc 0, `saguaro-ling` linked (the changed
  ling_model.cu compiled at sm_75), `ninja: no work to do` on the re-run.
- HIP: tools/hip_syntax_check.py configured once (scratch/hip-syntax, gfx1201) and its full 680-entry
  sweep stopped as instructed; the changed files' own compiles from compile_commands.json run
  -fsyntax-only: src/ling/ling_model.cu and src/ling/ling_main.cu (it includes the changed
  ling_model.hpp) - both clean. The first pass caught a real error (a const owner vector passed as
  the in-place out-owner), fixed before the re-run. tests/ling_unit_test.cpp has no HIP part (it is
  not in the HIP database - a CPU-only module) - no HIP check needed.
- Tests run (the plan names the step-4 test only): ling_unit_test - PASS (all parts, including the
  new part 16), rc 0.

## GPU tests left to the manager (none run here)

- A card run with the elastic cache off and experts on the drive, forcing one tail-restore read to
  fail (the drive's read error, or an injected fault): the request must end with "ling prefill: ...
  read failed at the tail restore - the slot stays free ...", the engine must stay up, and the next
  request must read the expert again and answer correctly. The same for a picture request's encode
  and for VRECLAIM ("ERR ...", then the next request re-reads).
- DS4_CHECK_LEND / SAGUARO_HY4_LEND_FAULT=once on their engines are unchanged by this job (no code
  changed there) - listed only because step 3's verdicts rest on those paths.

## Open questions

- None blocking. Noted, not done: the CHANGELOG 1.4.3 entry for the fix (added here - it is a
  user-facing wrong-answer fix, the section's first bullet's kind); the model host's report
  (/data/llm/saguaro-q1-ling-host-143/) was not read (outside the worktree) - ref/FAULT.txt's
  excerpt is what this job worked from.