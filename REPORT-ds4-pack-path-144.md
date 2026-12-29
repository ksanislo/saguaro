# REPORT-ds4-pack-path-144: a DeepSeek pack that was moved

Base: saguaro/q1-int-144 (6d02e6e96a). ref/RULES.md binds. CPU only here; no card ran anything, no engine started,
no nvidia-smi/rocm-smi load. Four commits: f68b090e56 (step 1), 8f23d164d8 (step 2), 481f1a48e2 (step 3),
b2dd8ce6af (the CPU tests); this report committed with -f per the branch's precedent (the plan names it a
deliverable; ref/RULES.md 12-28's exclude).

## What changed

**Step 1 - the DS4 pack's shards beside the pack (f68b090e56).** ds4.txt names the model's folder by its absolute
path (`model_dir <path>`; tools/ds4/pack.py:214, pack_gguf.py:683, pack_ernie55.py:345 write it). A moved or copied
model folder left the path stale and the load ended `<old path>: cannot open` (src/ds4/ds4_model.cu's Pack::load).
Now each file is taken from the named folder where it has the file - a file there is taken as it is, so mm3's and
hy4's short-file diagnostic ("outside its file") stays - else from the pack's parent folder's copy by name and size
(the file's need: its last tensor's end in tensors.txt; a truncated copy is no shard, as find_model_on_disk's whole
check says, saguaro.py:2719). One load line says which folder was taken:
`saguaro ds4: ds4.txt's model_dir <old>: N of M shards taken from <parent> (the pack's folder's parent - the named
folder is moved, or cleaned up)`. The shared helper is include/saguaro/core/pack_model_dir.hpp (host code, no
device). The Pack carries the resolved paths (a new `paths` member): the load's opens, the GGUF mapping's
open_direct/open_par, the Engram cache's file list (ds4_model.cu:5816) and the expert store's paths (ds4_model.cu:10130)
read them instead of rebuilding model_dir + name. Both saguaro-ds4 and the host read through this one Pack::load
(models/ds4/ds4_runtime.cpp:200's engine.load), so both take the fix. ERNIE-5.5 shares the reader.

**Step 2 - mm3's and hy4's readers, and the inventory (8f23d164d8).** Who stores absolute paths:

| pack | what it stores | reader | fix |
| --- | --- | --- | --- |
| ds4.txt (DeepSeek-V4.1-Flash, ERNIE-5.5) | `model_dir <absolute>` | src/ds4/ds4_model.cu's Pack::load | step 1 |
| mm3.txt (MiniMax-M3.1-Flash) | `model_dir <absolute>` (tools/mm3/pack.py:226, pack_gguf.py:368) | src/mm3/mm3_pack.hpp's Pack::load | step 2: same fallback, one line `saguaro mm3: ...`; mm3_model.cu:1633's O_DIRECT reopen reads the resolved paths |
| hy4.txt (Hy4-Flash) | `model_dir <absolute>` (tools/hy4/pack_gguf.py:220) | src/hy4/hy4_pack.hpp's Pack::load | step 2: same fallback, one line `saguaro hy4: ...`; absolute `file` entries stay as they are |
| GLM (native_experts.txt) | the shards' NAMES only ("absolute offsets in <name>", iq_pack.py:482-488 writes src.name) | glm_pack_index.hpp:21-56 + glm_model.cu:3256-3260 (`dir2 = pack_dir + "/.."`) | none needed: already found beside the pack, by name and the -NNNNN-of-MMMMM pattern |
| ik2 | no stored path: the CLI names the first shard, the siblings follow its -00001-of- pattern (ik2_main.cu:246-259); the Strata pack is one self-contained file | - | none needed |
| ling | no stored path: the CLI's --gguf/--model/-m names one GGUF (ling_main.cu:2832) | - | none needed |

hy4's `engram_scales` - a file NAME resolved against model_dir (hy4_model.cu:6241) - takes the same fallback, whole
by the table's rows (`tt->n(1) * 2` bytes) or it is not this table's. The helper was refined here: the named folder
is checked by presence alone, the size check guards the fallback copy (step 1's first cut checked both by size,
which would have changed mm3's "outside its file" diagnostic for a short file in the named folder).

**Step 3 - SAGUARO_DS4_DRAFT_VRAM with nothing to act on (481f1a48e2).** A pack without DSpark blocks (no mtp.*
tensors, a GGUF set's) or a setting asking for none (--dspark none -> g.n_mtp = 0) made draft_caps() fail the load
with "no DSpark blocks loaded (--dspark none)" although the caps have no block to cap. It now says one load line
(`saguaro ds4: DS4_DRAFT_VRAM=<v>: no DSpark blocks loaded (...): nothing to cap`) and the load stands. The value's
own syntax is still refused even with no blocks - a typo would act on another machine's pack. SAGUARO_DS4_DRAFT_COST
needed no change: saguaro-ds4 already notes it ("no DSpark drafter loaded, nothing to size", ds4_main.cpp:5614-5615)
and the model host names it as ignored (serve/families/ds4.py:93's IGNORED_ENV -> host_ignored), neither fails a
load. Both saguaro-ds4 and the host go through draft_caps (ds4_model.cu's Model::load), so both take the note.

**The CPU tests (b2dd8ce6af).** Small fake packs, no card, no engine:
- tests/pack_model_dir_test.cpp (new; registered in the root CMakeLists beside env_switch_test - host code only):
  the pack folder's parent (a trailing slash, a bare name, one under the root), the named folder's file taken as it
  is whatever its size, the parent's copy by name and size (a truncated copy is no shard, `from` stays unset), a
  sub-folder's file entry, no model_dir named, an empty file whole at need 0, no parent to take. The temp folder is
  removed on every way out (a guard's destructor; ref/RULES.md 12-28).
- mm3_spec_test's test_pack_path: the reader's own Pack::load over a pack whose model_dir is stale - the shard is
  taken from beside the pack, mapped and read through, the resolved path checked; a truncated copy beside the pack
  fails the load naming the path it tried first.
- hy4_spec_test's load block: the same over the test's existing fixture (model_dir /nowhere/Hy4-Tiny, tiny.gguf
  beside the pack), plus the truncated-copy refusal.

## Files

include/saguaro/core/pack_model_dir.hpp (new), src/ds4/ds4_model.cu, src/mm3/mm3_pack.hpp, src/mm3/mm3_model.cu,
src/hy4/hy4_pack.hpp, src/hy4/hy4_model.cu, tests/pack_model_dir_test.cpp (new), CMakeLists.txt,
models/mm3/tests/mm3_spec_test.cpp, models/hy4/tests/hy4_spec_test.cpp. No serve/ or saguaro.py change; no new
SAGUARO_* read, so no env_reads_allow.txt / SETTINGS.md row (the DRAFT_VRAM row's behaviour where it acts is
unchanged; docs/SETTINGS.md never said the no-blocks case failed).

## Tests run (one at a time, CPU only, TMPDIR inside the worktree)

Build: `cmake -S . -B scratch/build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=OFF
-DMAYA_ENABLE_HIP=OFF -DMAYA_BUILD_TESTS=ON` (clean configure).

- pack_model_dir_test: 23 checks, 0 failed.
- mm3_spec_test: 262 checks, 0 failed - the load's one line printed: "mm3.txt's model_dir .../gone: 1 of 1 shards
  taken from .../moved (the pack's folder's parent - the named folder is moved, or cleaned up)".
- hy4_spec_test: 124 checks, 0 failed - the same line over /nowhere/Hy4-Tiny.

The ds4 engine's own Pack::load (src/ds4/ds4_model.cu) has no CPU build path (the gap the 013c40091d review named:
kernels, cuBLAS): its wiring is covered by the helper's test, the mm3/hy4 readers' tests over the same helper, and
the syntax checks below; the load itself on a real pack is a card run (below).

## HIP and CUDA (built here, no GPU ran)

- HIP: tools/hip_syntax_check.py configured once (--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201, --build-dir scratch/hip-syntax); its full sweep of the
  database was stopped after the configure (the tool's own process group, killed by PID - no pkill -f); the
  integration runs the sweep once. The branch's three changed TUs through the database's own commands with
  -fsyntax-only (scratch/hip_changed.py): src/ds4/ds4_model.cu, src/mm3/mm3_model.cu, src/hy4/hy4_model.cu - all
  rc 0 for gfx1201. No HIP part, stated: include/saguaro/core/pack_model_dir.hpp, src/mm3/mm3_pack.hpp,
  src/hy4/hy4_pack.hpp (headers - they ride along in those three TUs' compiles); the three test files (CPU targets;
  the HIP configure runs MAYA_BUILD_TESTS=OFF, so the database carries no entry for them); CMakeLists.txt.
- CUDA: `cmake -S . -B scratch/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, then
  `cmake --build scratch/build-cuda --target maya-ds4 mm3_engine maya-hy4 -j 6` (nice -n 10): rc 0 - saguaro-ds4,
  libmm3_engine.a, saguaro-hy4 built. The only warnings in the log are pre-existing (src/core/weights.cpp's format
  ones, hy4_model.cu:10419/10491's - outside the branch's single hunk at :6240).

## The card tests, for the manager (none ran here)

1. The moved DS4 pack: take a DS4 pack whose ds4.txt's model_dir names a folder that exists, move (or copy) the
   model's folder so the path is stale, and start saguaro-ds4 on the pack: the load stands and says the one line
   (`saguaro ds4: ds4.txt's model_dir <old>: N of M shards taken from <the pack's parent> (...)`); the answers are
   the un-moved pack's. The same with SAGUARO_DS4_HOST=1 (the model host reads through the same Pack::load).
2. The truncated copy: a model folder whose shard beside the pack is cut short (one byte under its last tensor's
   end) still fails the load, naming the path it tried first - no silent short read.
3. SAGUARO_DS4_DRAFT_VRAM=32 with a pack that carries no DSpark blocks (or --dspark none): the load stands and says
   "nothing to cap"; with the GSQ pack (DSpark blocks; DS4-ON-HOST.md's test pack) the cap still acts as before
   (the drafter's blocks keep at most 32 VRAM experts each). SAGUARO_DS4_DRAFT_COST=1 with no drafter: the existing
   "no DSpark drafter loaded, nothing to size" line, the load stands.
4. The same moved-folder check for an mm3 and a hy4 pack (saguaro-mm3 / saguaro-hy4, or the host): the one line each,
   the answers the un-moved pack's.

## Open questions

- src/ds4/ds4_packinfo.cpp (--pack-info) still reports "model_dir ... is not there (moved, or cleaned up)" and the
  MISSING files although the load now succeeds beside the pack: the diagnostic and the load now part ways. Left as
  it was (the plan names the load); giving pack-info the same fallback is a small follow-up if the manager wants it.
- DS4_DRAFT_DEV / DS4_DRAFT_GPU still fail the load with no blocks (ds4_model.cu:8906, :8926): the plan names only
  DRAFT_VRAM / DRAFT_COST. The same note treatment would fit them if the manager wants it.
- The packers still write the absolute model_dir (unchanged by design - the fix is reader-side, and existing packs
  keep working): a pack written after a move still carries the stale path, and the reader copes.
- hy4's engram_scales fallback is compile-verified only (the engine's GPU load path); the card run above covers it
  where a hy4 pack carries the file.