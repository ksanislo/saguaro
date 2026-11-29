# G5 - Hy4-Flash: a low answer pauses mid-answer (audit Hy4: S) (Saguaro 1.2.5, dev from a26629dde / G2's branch)

Plan: `PLAN-g5-hy4-pause.md`; the audit row and gap: `ref/REPORT-a1-engine-parity.md`
(Hy4-Flash §2, "S priority: no mid-answer pause (READY only `stop`, hy4_main.cpp:958); PAUSE wire for solo").
The audit's cite predates G2: at this base the READY line already said `stop keepread` (G2's word); what was
missing was the `pause` word and the PAUSE wire. No server was started, no GPU was touched, no model was loaded.
Line numbers below are true at the tip of this branch (`aced5b392`).

## 1. What changed

**`src/hy4/hy4_main.cpp` - the PAUSE wire, as GLM's serve loop speaks it** (`src/program/generate.cpp:1318-1322`):

* `:428` - `Lines` gains `pause_req` / `pause_keep` beside `stop` / `wrap`.
* `:445-450` - the stdin reader takes `PAUSE` and `PAUSE keep`: it sets the two flags AND arms the same `stop` the
  read and decode already check. On this solo engine a STOP already keeps the state (the read's chunk gate
  `:1119-1122` and the decode's cancel `:1191-1193`, with the draft loops' checks at `:1251` / `:1277` clearing
  nothing - R122's keep), so PAUSE is that stop said as its
  own wire: the read stops at its next chunk boundary, the answer at its next decode check, the DONE says
  `cancel`, and the conversation stays live at the token reached - the next request of it reads/writes on from
  there. `keep` (GLM's first-slice form, its prompt anchored to a slot for the chat's next turn) needs nothing
  extra here: the one conversation's state holds the prompt as its own prefix, so a next turn whose history drops
  the written reasoning re-reads only what diverges.
* `:983` - READY: `READY %lld stop pause keepread` (was `stop keepread`).
* `:985-986` - the usage line names PAUSE; `:1021` - the unsupported-command ERR names it.
* `:1029-1030` - a GEN resets the pause flags with `stop` / `wrap`.
* `:1134-1137` / `:1299-1300` - when a pause ended the request, a stderr note says where the state stands
  ("paused at N of M prompt tokens" / "paused at N answer tokens"), like GLM's "glm slots: paused at ...".
* Header comment `:58-66` spells the READY line and the PAUSE wire.

**`serve/server.py` - the driver reads the word** (no functional change needed: `can_pause = "pause" in f[2:]`
at `:1594` has parsed the word since P124h):

* `:1659-1660` - the `engine_kind=hy4` fallback's cites re-anchored to the new engine lines, and the comment says
  the READY now carries `pause` too, so `can_pause` comes from the word and the fair slices / priority
  preemptions (`:6174-6203` reads, `:6233-6256` answers) send PAUSE / PAUSE keep to saguaro-hy4 instead of a bare
  STOP. The `keeps_stopped_read` rule stays the fallback for a binary predating the words.

**`serve/test_priority.py`**:

* `Hy4Read` (`:200-231`) - the driver's hy4 shape is now `can_pause = True` with a `pause(keep=False)` that ends
  the read at its next chunk boundary (its DONE says `cancel`, the conversation kept there) and tracks
  `resumed_from`; the answer phase stops at the next token after a pause too.
* `test_a_hy4_solo_read_is_cut_for_a_normal_request_and_resumed` (`:843`) - now asserts the cut went over the
  PAUSE wire (`pauses == 1`), the resume started at the boundary and not from 0, and the engine's own reused
  figure carries it ("prompt read continued: X of Y tokens reused").
* `TheReadKeepDriver` (`:1297-1345`) - hy4's READY shape is `stop pause keepread` and gives `can_pause` from the
  word (mm3 / ik2 unchanged: no pause); the source pin moved to `"READY %lld stop pause keepread\\n"`
  (`hy4_main.cpp:983`) plus the Lines reader (`l == "PAUSE" || l == "PAUSE keep"`); the wordless hy4 case
  (`:1279`) stays the older-binary fallback. Module docstring re-anchored.

**Behaviour for today's engines**: hy4's answers and reads are unchanged token-for-token - the pause cuts at the
same boundaries its STOP always cut at and keeps the same state. What changes is which wire the server sends:
with `pause` in READY, hy4 joins GLM on the PAUSE path, so the `SAGUARO_FAIR_READ_S` read pause (`:6172-6180`,
which needs `can_pause` and never fired for hy4 before) now works on it too - the same server feature on every
engine, as the house rules ask. Version skew is safe both ways: a new engine with an older server is read by its
words (`pause` parsed since P124h); an older engine with this server keeps the `engine_kind=hy4` fallback.

`engines/qfn` and `engines/qfn/serve/server.py` were not touched, so `serve/qfn_engine.py` is unchanged and
`tools/saguaro/extract_qfn_engine.py` had nothing to re-extract.

## 2. Commits

1. `a22280345` - hy4: the PAUSE wire + READY word.
2. `d51421cd4` - serve: the hy4 fallback's cite and the word said.
3. `aced5b392` - test_priority: the pause word in the hy4 driver shape, the fake, the pins.

## 3. Build (CUDA sm_75, new dir) and the HIP check

Fresh dir `scratch/build-g5-hy4-pause`, CUDA 13.1 (`/usr/local/cuda/bin/nvcc`), host g++ 14.2:

```
cmake -S . -B scratch/build-g5-hy4-pause -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -G Ninja
cmake --build scratch/build-g5-hy4-pause --target maya-hy4 -j 10   # -> saguaro-hy4  11m46s  clean
```

No new warnings: only the pre-existing `#3012-D` (`mm3_os.hpp:159`) and `#177-D` (`ffe`, `hy4_model.cu:6968`) -
the same two G2 logged. A host `g++ -fsyntax-only` of `src/hy4/hy4_main.cpp` (CUDA includes) passes.

**HIP syntax check: not run here.** `tools/hip_syntax_check.py` needs ROCm's clang; this PC has none
(`/opt/rocm` absent, no clang / clang++ / hipcc). What was run: `python tools/check_hip_compat.py` -> **PASS**
("every CUDA name and header the HIP build compiles has a mapping, and no inline PTX", exit 0). `maya-hy4` is
built under `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP` (CMakeLists.txt:817-819), so `hy4_main.cpp` does compile for
HIP; what this task adds there is host-side only - two `std::atomic<bool>`, an `std::atomic::store/load`,
`std::fprintf`, `std::strcmp` - no CUDA API, no mapping needed.

## 4. What ran, one at a time, and its results

Python (venv `/opt/llm/saguaro/.venv/bin/python`):

| run | at | result |
|---|---|---|
| `python -m unittest serve.test_priority` | after steps 1-3 (`aced5b392`) | **Ran 82, OK**, 109 s |
| `python -m unittest serve.test_priority.TheReadKeepDriver serve.test_priority.ReadsPreempt.test_a_hy4_solo_read...` -v | same | **Ran 9, OK** |
| negative check of the pins | same | `"READY %lld stop pause keepread\\n"` and the Lines-reader pin are both absent from `git show HEAD~2:src/hy4/hy4_main.cpp` - they fail without step 1 |
| `python -m unittest serve.test_server` | final tip | **Ran 186, OK**, 76 s |
| `python tools/check_hip_compat.py` | final tip | **PASS**, exit 0 |

Engine unit tests built in the sm_75 tree and run one at a time (the host-only ones - a card's tests were left
for the card):

| test | result |
|---|---|
| `hy4_plan_test` | `ok`, exit 0 |
| `hy4_populate_test` | `ok`, exit 0 |
| `hy4_ring_test` | `ok` (5461 resumes refused / 6139 taken), exit 0 |

Not run: the GPU-required tests (`hy4_kernels_test`, `hy4_experts_test`), any server, any model load - the plan
forbids it, and no model is installed here.

## 5. What a card test must check

1. **The words on the wire** - start `saguaro-hy4 --serve` and read its READY: `READY <ctx> stop pause keepread`;
   the stderr usage line lists `STOP, PAUSE, WRAP, QUIT`; an unknown command ERRs with PAUSE named.
2. **The server's flag follows the word** - in a live server, the hy4 driver reports `can_pause` True (read it
   from the behaviour below or from `StrataEngine.can_pause`); a LOW long prompt read beside a short NORMAL one
   must now step aside over PAUSE (it did over STOP before - same position, same continuation), and with
   `SAGUARO_FAIR_READ_S` set, a long low read must pause for waiters on its timer too (new: it never could
   before, `can_pause` was False).
3. **A mid-answer pause keeps the state** - a LOW long answer beside a short NORMAL/HIGH request: the server
   sends `PAUSE` (or `PAUSE keep` on the first slice); the engine's stderr says "hy4 serve: paused at N answer
   tokens: the state is kept there", its DONE says `cancel`, and the resumed call (prompt + written tokens)
   reuses all of it - the next `PP reused` / `DONE reused` is the full prompt + written length, never 0.
4. **A mid-read pause keeps the read** - the shape of `scratch/card-test-lost-read.sh` for a hy4 config: one
   ~100K low prompt cut a few times by short requests; each cut's next `PP reused` is the chunk it stopped at,
   every chunk read exactly once across the cuts.
5. **The answers are the same as before** - the whole point is that nothing about the tokens changed: the same
   greedy question, with and without the cuts, must match the pre-G5 engine exactly (the pause cuts at the same
   boundaries the STOP always did).
6. **`PAUSE keep` on the first slice** - the server sends it when the request has written nothing yet
   (`keep=len(cur)==len(ids)`); the engine must accept it (it does - same as PAUSE here) and the next turn of
   that chat, whose history drops the reasoning, must re-read only what diverges from the kept prompt.

## 6. Open questions

1. **PAUSE and STOP are the same cut on hy4 today.** The wire exists so the server's pause-gated features
   (`SAGUARO_FAIR_READ_S`, the PAUSE branch of the preemptions) reach hy4, and so the engine says what it can
   do; but the engine has no behaviour that differs between the two words. If a future hy4 keep (a snapshot at
   the pause point, like ik2's or GLM's `pause_snapshot`) wants to tell them apart, the flags are already there
   (`pause_req` / `pause_keep`).
2. **`PAUSE keep` does nothing extra on one conversation.** GLM anchors the paused request's *prompt* state in a
   slot because its next turn's history may differ from the written answer; hy4's single state holds the prompt
   as its own prefix, so the next turn re-reads only the divergent tail. That is correct but costs the
   re-read - if card runs show that re-read hurting long chats, a hy4 slot for the paused prompt (its
   `SlotStore` already parks conversations on disk) is the follow-up, not a wire change.
3. **No card or CI HIP evidence** (as in G2): the HIP syntax check needs ROCm's clang, absent here; CI's
   `qfn-hip-compile` job builds `engines/qfn`, never `src/hy4`. Someone with ROCm should run
   `python tools/hip_syntax_check.py src/hy4/hy4_main.cpp`.
4. **The audit's cite `hy4_main.cpp:958`** ("READY says only stop") was already stale at this base (G2's
   `keepread`); the plan's wording kept it. The gap it named - no `pause` word, no PAUSE wire - is what this
   task closed.
