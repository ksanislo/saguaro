# save-room-145 - a full session folder stops refusing the newest chats

Commits: `366b3eca9d` (the rule), `e77b499190` (the tests), this report. 6 files, +473 / -25.
No new setting, no card run, nothing pushed.

## The rule

`Store::dir_room` (runtime/conv/src/store.cpp:2070) used to let only the files of `Tier::file` records go. It now
has two pools of files that may go, and a plain refusal in front of both:

1. **A chat larger than the whole limit is refused once, plainly** - `need > dir_cap` (store.cpp:2100): no file that
   could go makes room for it, so nothing is evicted for a save that could never fit. This is QFN's rule
   (`make_room_locked`'s `fits`), ported.
2. **The file tier first**: a record that has already left the RAM, its file the folder's only copy of a cold chat -
   exactly today's set, unchanged.
3. **Then the records whose state is wholly in RAM** (`Store::ram_whole`, store.cpp:2289): their file is a copy beside
   the RAM one, so dropping it leaves the chat answerable. `Store::forget_file` (store.cpp:2329) removes the file and
   marks the record `unsaved_for_room`; the record stays on its tier.

Never a record that is `busy`, has a save or a read under way, has a `fetch`, or is the record whose save asks
(`self` - its file is in use). Within a pool: least recently used first, roots last, as in `settle`.

A part whose bytes are only in the file disqualifies a record from pool 3 - a windowed part's cells that slid out of
both its regions, a pinned part's kept region gone, a parked record whose RAM copy is gone. Then its file is the only
copy of them and pool 2's rule applies to it instead (it is on the file tier, or it is not saved at all).

**No churn** (item 2). A record with `unsaved_for_room` is not saved again at once only to push another file out:
`Store::rest_in_file` (store.cpp:1969) says so and returns 0, and `HostLoop::idle_for` (runtime/sched/src/host_loop.cpp:2483)
skips it. It is saved when it is used again (`begin_save` writes it; `Store::saved`, store.cpp:2367, clears the flag)
or when it has to leave the RAM for good - `leave`, the exit save and `send_out` keep calling `begin_save` directly,
never `turn_save`, so a chat is always saved when it has to go.

**No repeated tries** (item 3). `Store::turn_save` (store.cpp:2270) is the periodic turn save's try; `begin_save`
remembers the refusal on the record (`Store::refuse_room`, store.cpp:2256: its stamp, its token count, the folder's
epoch, the writer's replaced-file count, and the cause without its figures - `room_cause`, store.cpp:2062). The try is
not made again, and nothing is said, until one of those changes: a file gone from the folder (`dir_epoch_`, bumped by
`dir_room`, `drop`, `load_dir`'s sweep and the writer's flusher - `SessionIo::replaced_gone`,
runtime/conv/include/saguaro/conv/session_io.hpp:100), the record used (`touch`) or dropped, or a new turn (its token
count moved). One line per chat and cause, not one per try. `HostLoop::save_due`
(runtime/sched/src/host_loop.cpp:2515) prints a refusal itself only when the cause is a new one for that chat, and as
before for any other failure.

Saves stay a cache: `turn_save` is called only from `save_due` / the idle passes, never from an answer's path, and a
refusal never ends or delays a running answer (D-060).

## QFN's rule

`engines/qfn/src/core/session_dir.cpp:1746` `SessionDir::make_room_locked(need, why)`:

```cpp
    const auto over = [&] { return need > cap || used > cap - need; };
    // a write that would not fit even with every file that may go gone evicts nothing: it is refused
    uint64_t kept = used;
    for (size_t i = 0; i < entries_.size(); ++i)
        if (evictable_locked(i)) kept -= std::min(kept, u.entry[i]);
    const bool fits = need <= cap && kept <= cap - need;
```

and what may go, `session_dir.cpp:1738`:

```cpp
bool SessionDir::evictable_locked(size_t i) const {
    const Entry& e = entries_[i];
    if (e.state != State::idle) return false;   // being read, preloaded for the cache, or written
    for (const auto& w : tracks_)               // a live conversation's own file (its turn saves extend it)
        if (const auto t = w.lock(); t && !t->path.empty() && t->path == e.path) return false;
    return true;
}
```

The drop is the smallest `seq` - `session_dir.hpp:399`: `uint64_t seq = 0;   // recency: higher is newer` - one
`say(...)` per eviction (`drop_entry_locked`, session_dir.cpp:1588), and the refusal names the cap with its value and
the folder's present figure.

Ported: the `fits`-or-refuse-and-evict-nothing rule (pool order item 1 above), "never a file in use" (busy / save /
fetch / `self`), and least-recently-used-first with roots last.

**Divergence, stated as ref/RULES.md asks.** QFN never drops a live conversation's own file - `tracks_` rules it out -
so a QFN folder only ever loses files no conversation is using. Pool 3 here is new: the plan asks for the files of
idle records in RAM to go too, because with more RAM than the limit nearly every file belongs to such a record and the
chat used last is the one that is never saved (the bug this job fixes). The consequence is deliberate: dropping a
pool-2 file drops the chat (the record goes with its file, as today), dropping a pool-3 file keeps the chat
answerable from RAM and unsaved. A QFN folder cannot be in the state this branch fixes; that is the point of the port.

## The order between the two kinds (the plan asks for it written down)

File tier first, then the in-RAM records', each pool LRU with roots last.

- A file-tier record has already left the RAM: its file is the coldest thing in the folder and the last eviction the
  size limit exists for. It is also the set QFN's rule covers, so today's behaviour for those records is unchanged.
- Dropping a pool-3 file costs a restart round trip for a chat that is still here and answerable; dropping a pool-2
  file costs the chat. Spending the cheaper loss first is the order the plan's "the folder keeps the most recently
  used chats" wants.
- The trade-off this accepts: a cold chat that has left the RAM can be dropped to make room for a newer chat that is
  still in RAM. That is the intended reading of "keeps the most recently used" - the folder keeps what is newest, not
  what is cheapest to keep.

## Lines changed

| file | what |
| --- | --- |
| `runtime/conv/include/saguaro/conv/store.hpp` | `Record::refused_stamp / refused_tokens / refused_epoch / refused_flushed / refused_cause` (:208-216), `Record::unsaved_for_room` (:221), `StoreStats::room_refusals` (:275), `Store::turn_save` (:368), `dir_room`'s `self` and the new helpers (:524-533), `dir_epoch_` (:572) |
| `runtime/conv/src/store.cpp` | `rest_in_file`'s no-churn branch (:1969), `old_files`' `gone` count (:2035), `room_cause` (:2062), `dir_room`'s plain refusal and the two pools (:2070-2185), `begin_save`'s `self` and `refuse_room` (:2198-2254), `refuse_room` (:2256), `turn_save` (:2270), `ram_whole` (:2289), `forget_file` (:2329), `saved` clearing the flag (:2367), `load_dir`'s sweep bumping the epoch (:2875), `drop` bumping the epoch (:2979) |
| `runtime/conv/include/saguaro/conv/session_io.hpp`, `runtime/conv/src/session_io.cpp` | `SessionIo::replaced_gone()` (:100, :134) and the flusher's count (:486) |
| `runtime/sched/src/host_loop.cpp` | `idle_for` skips a chat whose file went for room (:2483), `save_due` uses `turn_save` and prints a new cause only (:2515-2525) |
| `runtime/conv/tests/store_test.cpp` | `save_room_cases` (:1321-1567), called from `main` |

## Tests

`runtime/conv/tests/store_test.cpp`, `save_room_cases` - fake device (a malloc-backed `PartMemory`), no GPU, no engine:

- **the newest chat saves**: a folder at three chats' files takes a fourth; the coldest in-RAM record's file goes, the
  record stays on its tier with `unsaved_for_room`, the line names its token count, `match` still finds it from RAM,
  and after its next turn its file is back - then the next coldest gives its room.
- **no churn**: `rest_in_file` on such a record returns 0 with "its file went for room" and writes nothing.
- **the exclusions and the order**: a busy record, one on the file tier being read back (`fetch`), and one whose
  parked bytes are gone all keep their files; the file tier's file goes before the coldest in-RAM record's.
- **no repeated tries**: five more `turn_save`s after a refusal are skipped in silence (`room_refusals` stays 1, one
  line); a new stamp and a new turn retry and are refused again with no second line for the same cause; after a file
  leaves the folder the gate lifts and the save goes.
- **a chat larger than the limit**: refused plainly, one line, gated after, and the one file already in the folder is
  untouched.
- **restart**: three files stand, `load_dir` brings back three, the newest chat matches and the one whose file went is
  a new chat.
- **no cascade**: 3 chats x 4 turns are 3 + 12 saves exactly, `room_refusals` 0, and the bytes written stay near one
  save per turn.

Negative controls (the tests must fail without the feature): with `dir_room`'s pool-3 loop disabled, 10 of them fail;
with `turn_save`'s gate removed, the gating and the plain-refusal cases fail. Both controls were built and run, then
thrown away - the tree is unchanged.

## Builds and runs (no card, no GPU)

- **HIP**: configured once with `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, its full sweep stopped after the configure, then
  `-fsyntax-only` on the three changed sources through their `compile_commands.json` entries - `store.cpp`,
  `session_io.cpp`, `host_loop.cpp`: all three OK. `store_test.cpp` has no HIP part and is not in the HIP build's
  database (the tests are not part of it). The 668-file sweep is the integration's.
- **CUDA**: `scratch/build-cuda`, `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF`, target
  `saguaro-model` (the library the change touches is `saguaro_host`, CMakeLists.txt:4030, which it links): 321/321,
  exit 0. sm_75 is mangonel's card (docs/RELEASE-CHECKS.md:44, 4x Tesla T4); `native` was not used, so nothing
  queried a card.
- **Whole ctest**: `scratch/build-cpu` (Release, `MAYA_BUILD_TESTS=ON`), 880/880 targets, then the 12 `EXCLUDE_FROM_ALL`
  test targets built explicitly (they are registered but not in `all` - pre-existing, unrelated to this change), then
  `CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-cpu --output-on-failure -j 4`: **100% tests passed, 0 failed
  out of 301** (254 s). `store_test` 35 s, `store_stress_test` 18 s, `session_cap_test` 6.7 s, `qfn_store_test` 21 s
  all passed.

## What a card run should show

On mangonel's 64 GiB session folder with its 66 files, in busy hours:

- `turn save: conv: the session folder's size limit ... leaves no room` falls from 300-620 an hour to about none -
  the newest chat's file gets its room from a colder chat's file instead.
- What replaces it, at most one per save that needs room: `[host] the session folder is at its size limit: the file of
  a chat of N tokens in RAM leaves for room - it stays, unsaved, until it is used again or leaves the RAM`.
- `[host] turn save: ...` lines: at most one per chat and cause, where today the same refusal is said 140-240 times.
- After a restart the newest chats come back; a chat whose file went for room and was never used again comes back as
  a new chat (its tokens were never lost while it stayed in RAM).
- No answer is slower or cut short: the turn save is still only tried from `save_due` and the idle passes, and a
  refusal never ends or delays one.
- A chat that has to leave the RAM (parked past `keep`, sent out, the exit save) is written whatever the folder holds -
  `leave` / `save_all` / `send_out` do not go through the gate.

## GPU tests left to the manager

None of this change's tests need a card (`save_room_cases` uses the malloc-backed fake). The card gates a manager
would own: an engine run on mangonel's T4s with a real session folder at its limit (the figures above), and
`store_hip_ram_test` / `store_stress_test` against real card memory rather than `maya_gpu_fake`.

## Open questions

- None blocking. One judgement call worth a review: pool 2 before pool 3 means a chat that has left the RAM can be
  dropped for a newer chat still in RAM (written up above). The alternative - RAM records' files first - would keep
  every chat alive but would evict the coldest files last, which is the opposite of what the size limit is for.