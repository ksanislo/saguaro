# REPORT-read-company-144: a chat that pauses for a moment does not come back to a 21 s wait

Base: `saguaro/q1-int-144`. The P40's log (`ref/p40-ikwon-engine.log`, measured 12-29): at 01:45:06 a short chat's thinking budget ended - the server cancelled its slot (7) and sent the rest as a new request. The long read's chat stood still: its next chunk was a whole 8192-token one (16-21 s on the card, `ref/p40-wait-chunk.txt`), and slot 7's `done (cancel)` went out at 01:45:27.613 - 21 s after the chunk it should have preceded had started (01:45:06.5). `SAGUARO_HOST_READ_WAIT_CHUNK=1` changes nothing on this shape (`ref/p40-wait-chunk.txt`): a cancelled row does not count in `decoding()` and the queue is still empty, so `read_chunk()` gave the read a whole chunk.

Four commits:

- `28b2823164` - the rule (item 1): a read that had company keeps short chunks for 20 s after the company left (`SAGUARO_HOST_READ_COMPANY`, off until measured).
- `2e7443682e` - the cancel ordering (item 3): a cancelled row ends before the read's next chunk, not a whole chunk after it. No switch - a plain ordering fix, as the plan allowed.
- `13de49667e` - the lone gate (item 4): `lone_read()` takes no lone call within the company's window; it follows the switch.
- `62af7e5757` - the test cases (items 2 and 5): the log's cancel + resubmit, the 5 s and 35 s gap on the test clock, the never-had-company read, two long reads, the lone gate - both seats.

---

## 1. The rule (`SAGUARO_HOST_READ_COMPANY`, off by default)

Constants `runtime/sched/include/saguaro/sched/host_loop.hpp:66-68`: `kReadCompanyMs = 4000.0`, `kReadCompanyLeast = 2048`, `kReadCompanyS = 20.0`; the switch at `:111` (default `false`), the mark at `:336` (`Row::company_at`).

- **The mark** - `note_company()` (`runtime/sched/src/host_loop.cpp:567-576`), called every step before any read is sized (`step()` at `:398`): a reading row is marked when another row was in use during the step (a cancelled one too - it IS the company of the log's shape, and it is still in use when the mark is made) or a request was queued. It runs every step, so the window is measured from the LAST moment of company.
- **The chunk** - `read_chunk()`'s company path (`host_loop.cpp:517-521`): with nobody decoding or waiting right now, `read_company_chunk()` (`:550-556`) sizes the next chunk at the read's own measured rate (the unmeasured default `kReadWaitUnmeasuredTokensPerMs` until measured) x `kReadCompanyMs`, rounded down to the 256 pass, never below `kReadCompanyLeast`, never above the whole chunk - `read_wait_chunk()`'s rule for the read alone but recently kept company. After `kReadCompanyS` alone (`company_recent()`, `:558-561`, against `store_.now()`): the whole chunk again - a chat that is gone for good does not keep a read small.
- **A read that never had company** (item 2): `company_at` is never set, `company_recent()` is false, the whole chunk from the first to the last token - the same calls as with the switch off. Pinned by test case 3 (below).
- The load line (`app/model_host/host_main.cpp:1393-1398`): `[host] SAGUARO_HOST_READ_COMPANY is on: a read that had company keeps chunks of about 4 s (at least 2048 tokens) for 20 s after the company left - a cancelled chat's rest does not wait a whole chunk; a read that never had company keeps its whole chunk`.

## 2. The cancel ordering (item 3, no switch)

`end_cancelled()` (`host_loop.cpp:582-585`) ends a cancelled row outside a lane group. `step()` calls it at `:403` - after `note_company()` (`:398`, the mark survives the ending), before `read_rows()` (`:405`): the done goes out before the next chunk, not a whole chunk after it (the log's 21 s). The second call at `:415`, after `decode_turn()` (`:408`), ends the rows whose read was still under way at the first call - it landed during the step. The answers are unchanged; only when an already-cancelled row's done goes out moves.

## 3. The lone gate (item 4)

`lone_read()` (`host_loop.cpp:587-593`) gained `!company_recent(r)`: `lone_chunk` (Ling's and the others') sizes the call for a read that STAYS alone; a read within the company's window takes the company chunk instead, or the lone call would hand it the big chunk the rule exists to avoid. It follows the switch - with the switch off, `company_recent()` is false and the lone read is as before.

## 4. The tests (items 2 and 5, `app/model_host/tests/host_loop_test.cpp`, `read_company_cases`, both seats)

`read[]` holds the chunk ENDS, and the read's last chunk ends at the reply-start checkpoint (`prompt's end - 1`), then one last token - the shapes below.

1. **The log's cancel + resubmit** - the cancelled row's done before the long read's next chunk past 1024 (`Rec::order`, both ways), and the chunk itself the company's 3328 (0.853 tok/ms x 4000 ms, the read's own measured rate - `beside_ms` 250 keeps the beside chunks at the 512 floor so the rate stays measured), not the whole 4095-to-checkpoint; the resubmitted rest (`cat(p1, toks, next prompt)`) answers `toy_greedy`, finish `length`.
2. **The gap, on the test clock** (`sc.clock`, no sleeping tests) - `beside_least` 256 keeps the beside chunks under the 512-token measuring floor (`host_loop.cpp:1166`), so the first company chunk comes at the unmeasured rate: 0.512 x 4000 = 2048 exactly. Its 3600 ms hold measures 0.569 tok/ms - the first measurement sets the rate with no EMA, so a 3328 chunk at a 600 ms hold would measure 5.5 and lift the NEXT company chunk to the whole 4096, indistinguishable from expiry; 0.569 keeps the 5 s-in chunk a company-sized 2048 instead. Its 1800 ms hold lifts the rate to 0.853, so a window that never ended would size the 35 s-in chunk 3328 - the test sees the whole 4095 to the checkpoint (the window is over).
3. **A read that never had company** - `{4096, 6143, 6144}`, identical with the switch on and off (item 2).
4. **Two long reads** - each had the other as company, and the rule is for a read ALONE again (`reading_rows <= 1`): identical whole chunks on and off.
5. **The lone gate** - `lone_chunk` 8192 on a yielding family: off, the lone call takes the rest; on, the read takes the company chunk (4352) and no lone call within the window.

`host_loop_test` rc 0 on both seats; under ctest 85.1 s of its 120 s timeout.

## 5. What saguaro-qfn does in the same gap (item 6) - the same hole; nothing to port

QFN's cap is `beside_chunk` (`engines/qfn/include/saguaro_qfn/program/batch_read.hpp:39-48`): a chunk of about `kBesideChunkBudgetMs` (1000 ms) at the read's measured rate, floor 512, never above the whole chunk - the rule `read_company_chunk()` is sized by. But its gate is "a slot is answering RIGHT NOW": the piece loop caps only under `batch_on()` (`engines/qfn/src/program/generate.cpp:16985-16988`), and the comment says it outright - `:16967` "a solo read (nothing answering) keeps the big chunk"; the admission cap at `:11814` (`if (batch_on()) P = beside_chunk(P, 0.0)`) carries the same rule (`:11807-11813`: "A run that starts while nothing answers keeps the big chunk").

So in the log's gap - the company's slot leaves (cancelled or finished), the read is alone again, the chat's rest is resubmitted - QFN lifts the cap at once and hands the resubmitted read the big chunk: the same hole the P40's log shows, 21 s and all. QFN has no "had company within the last N seconds" window - there is nothing better to port. What this plan adds beyond QFN, named as such: the window itself (`kReadCompanyS` = 20 s from the last moment of company, `note_company()`), and the mark that survives a cancel. The sizing rule is QFN's, ported (`beside_chunk` -> `read_company_chunk`, with `kReadCompanyMs` in place of QFN's 1000 ms budget - the log's chat can wait 4 s per chunk, not 1, and the whole chunk's 21 s is the thing to avoid).

## 6. Verification and disclosures

- `host_loop_test`: rc 0, both seats, all five cases; ctest 85.1 s (TIMEOUT 120).
- `tools/check_env_ban.py` rc 0 (3205 reads, all in the allowlist). The new switch needs no `config/env_reads_allow.txt` entry and no `docs/SETTINGS.md` row: it sits in `app/`, outside the ban scan's trees (precedent `cf0047a985`; `tools/gen_env_switch_table.py:23`). `tools/gen_env_switch_table.py --check` rc 0.
- HIP: the changed sources in the HIP build - `runtime/sched/src/host_loop.cpp`, `app/model_host/host_main.cpp` - pass `-fsyntax-only` with the gfx1201 syntax toolchain, on the check tool's own configure database (758 entries), changed files only, no sweep (`scratch/hip_check_144.py`, log `scratch/hip_check_144.log`). `app/model_host/tests/host_loop_test.cpp` has no HIP part: the HIP configure runs `MAYA_BUILD_TESTS=OFF`, so it is not in the database.
- CUDA: the touched targets (`saguaro_host`, `host_loop_test`) compile no CUDA sources - no `.cu`/`.cuh` file exists under `runtime/sched` or `app/model_host`, and `MAYA_ENABLE_CUDA` is off in this configuration - so there is nothing to build with nvcc. The change is host-side scheduler code only.
- The switch is off until measured on a card (RULES.md item 7). With it off, every behaviour above is as before, except the cancel ordering (item 3), which is switch-less by the plan's own allowance and moves only when an already-cancelled row's done goes out.
- The gap case's staged holds (3600/1800/0 ms) are the test's own arithmetic, not the rule's: the rule sizes chunks by the card's measured rate; the holds exist only to land the toy's measurements on the rates the case pins (section 4.2).

## 7. The exact card commands (for the manager - the P40)

The change is host-side; no GPU test binary owes a run beyond the host loop on the card. Build the branch on the card (the manager's CUDA build), then:

**A. The log's shape, switch on.** Start `saguaro-model` with `SAGUARO_HOST_READ_COMPANY=1`, on the P40 row that produced `ref/p40-ikwon-engine.log` (Inkling, the 8192-token read). Reproduce the log's condition: one chat in a long prompt read when a second chat's thinking budget ends, so the server cancels its slot and resends the rest. **Expect:** the load line above at start; the cancelled slot's `done (cancel)` line BEFORE the resubmitted read's next chunk line (the log had it 21 s after); the resubmitted read's chunk ends advancing in steps of about 4 s at the card's measured rate (at least 2048 tokens each - about 3328 at the log's 0.853 tok/ms) for 20 s from the cancel, then whole chunks again; the chat's rest answers.

**B. The same shape, switch off.** **Expect:** the log's shape unchanged - the 21 s wait and the late `done (cancel)` - this is the measurement baseline the rule must beat.

**C. A read that never had company, on and off.** **Expect:** identical chunking both ways (item 2 - the rule costs a solo read nothing).

### GPU tests owed (the manager runs the cards)

1. A and B on the P40 (the log's row): the cancel + resubmit shape, chunk ends and the `done (cancel)` position in the engine log.
2. C on the P40: a solo long read, switch on vs off, identical chunk ends.
3. Nothing else: no kernel, no engine, no device-side code changed.