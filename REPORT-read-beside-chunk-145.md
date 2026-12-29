# REPORT-read-beside-chunk-145: a chat that comes during another's long read waits a second, not four to six

Base `50c222fd6d` (branch `saguaro/q1-read-beside-chunk-145`). PLAN-read-beside-chunk-145.md; ref/RULES.md binds.
(Step 1's line citations are the base's; steps 2-3's are this branch's HEAD.)
Measured 12-28 on a Tesla P40 (ref/p40-ling-parallel2.txt): a 29-token prompt sent 2 s into a 29565-token read got its
first word after 3.94 s and wrote at 15.1 tok/s; the read itself took 95.45 s to its first word. The wait is one read
chunk - Ling's 2048-token chunk at ~310 tok/s is 6.6 s of read, and the host hands the whole chunk to the read before
the chat's first window. The same shape on Inkling - the manager's 12-28 addendum (PLAN:16-19), measured on the
ik2-room-144 merge state (4096-token chunks, 24.4K: 61.8 s, a chunk of about 10 s): a chat sent 2 s into that read
waited **16.8 s** for its first word and wrote at **8.2 tok/s** (with 2048-token chunks: 5.9 s / 14.7 tok/s). The
16.8 s is more than one ~10 s chunk - the addendum's "find out why", answered in step 3 ("Why 16.8 s is more than one
chunk"): the measured build had no host ordering for ik2, so the chat's read went in behind the long read's next whole
chunk - the prompt went in at the chunk AFTER next. This branch's base carries the ordering (host-late-prompt-144),
and this plan's switch sizes the chunks after the arrival.

## Step 1 - the reference (saguaro-qfn) and what the host already has

### saguaro-qfn bounds it three ways, all quoted

**(a) The chunk beside running answers, sized by TIME - the exact rule this plan asks the host for.**
`engines/qfn/include/saguaro_qfn/program/batch_read.hpp:31-38`:

> "PLAN gate-read-stall (b), MANAGER FINDING 12-08 13:20): the real 3.2 s gap of the 1.3.5 gate was one 16K prompt
> chunk read beside live slots - the slots get a window only between chunks, so one chunk must stay under ~1 s at the
> host's measured read rate (the GLM precedent: SAGUARO_GLM_PREFILL_BESIDE's 1024-token chunks beside running
> conversations). `tokens_per_s` the host's measured prompt-read rate (<= 0: unmeasured - the conservative default
> stands in, under the slowest rate the gate's hosts measured); `budget_ms` what one chunk may take (~1 s); `floor` the
> smallest chunk (a chunk under it trades its fixed cost for decode gaps - SAGUARO_GLM_PREFILL_MIN_CHUNKS' 512).
> Returns the chunk the read takes: never above `chunk` (a solo read's big chunk stands), never under `floor`."

with the named constants at `batch_read.hpp:39-41`:

```cpp
inline constexpr double kBesideChunkBudgetMs = 1000.0;
inline constexpr int64_t kBesideChunkFloor = 512;
inline constexpr double kBesideUnmeasuredTokensPerS = 512.0;
inline int64_t beside_chunk(int64_t chunk, double tokens_per_s, double budget_ms = kBesideChunkBudgetMs,
                            int64_t floor = kBesideChunkFloor) {
    chunk = std::max<int64_t>(chunk, 1);
    const double rate = tokens_per_s > 0.0 ? tokens_per_s : kBesideUnmeasuredTokensPerS;
    const int64_t by_time = static_cast<int64_t>(rate * budget_ms / 1000.0);
    return std::min(chunk, std::max(floor, by_time));
}
```

QFN applies it inside the read loop, `engines/qfn/src/program/generate.cpp:16963-16990`:

> "While >= 1 slot has an answer in progress, the read's chunk is capped to ~1 s at the read's own measured rate
> (beside_chunk, batch_read.hpp - the GLM precedent SAGUARO_GLM_PREFILL_BESIDE's rule); a solo read (nothing
> answering) keeps the big chunk."

The rate there is measured from the pieces already read of this very chunk loop (`rate = (q - a0) * 1000.0 / ms`,
`generate.cpp:16988-16989`). Metal is exempt (`generate.cpp:16977-16985`): there a chunk's cost is mostly the pass
over every streamed expert (~4,700 a chunk on Qwen4-35B-A3B UD-Q4_K_XL, M2 Max 32 GB) whatever its rows, so the
512-token floor paid that pass four times a 2048-row chunk (512 rows 1.8 s, 2048 rows 3.8 s beside a decode).

**(b) The slices between answers - the give-way, where the read and the answers cannot run at once.**
`engines/qfn/include/saguaro_qfn/program/read_turns.hpp:22-27` (header comment, lines 1-8):

> "Without turns the slots wait for the whole read: a short question asked during a 45K read was read at once, then
> waited 58 s for its first token (M2 Max, 12-23), and an answer already running stops for as long. With them the read
> stops at a chunk's end once it has had its turn while a slot decodes (the give-way hook, Prefill::stop_at_chunk), the
> slots decode for a turn, and the read goes on from its slot. A read with no slot decoding is never stopped."

```cpp
inline constexpr double kReadMs = 2000.0;     ///< a read runs at least this long before it stops for the answers
inline constexpr double kPauseMs = 2000.0;    ///< what one chunk of such a read may take while a slot decodes
inline constexpr int64_t kChunkFloor = 1024;  ///< a smaller chunk pays the pass over the streamed experts too often
inline constexpr double kAnswerMs = 10000.0;  ///< the most the answers get between two chunks of the read
inline constexpr double kStuckReadMs = 30000.0;  ///< a read goes on so long after a turn in which no slot could decode
```

and the chunk it reads in that state, `read_turns.hpp:64-68`:

```cpp
inline int64_t small_chunk(bool applies, bool decoding, int64_t chunk, double tokens_per_s, bool was_stuck = false) {
    if (!applies || !decoding || was_stuck) return 0;
    const int64_t c = beside_chunk(chunk, tokens_per_s, kPauseMs, kChunkFloor) / 256 * 256;
    return c > 0 && c < chunk ? c : 0;
}
```

The default is on with CUDA and on the Mac, off with HIP (`read_turns.hpp:29-31`): "on with CUDA (P40, experts from
the file: an answer's longest pause 106.5 -> 2.7 s) and on the Mac (M2 Max, a 100K read: a new short chat's first word
163-171 -> 5 s, a running answer's longest pause 174-186 -> 7.5 s), off with HIP, where it is unmeasured."
Env: `SAGUARO_READ_TURNS` (`read_turns.hpp:41-44`, read at `generate.cpp:4218`, `11020`).

**(c) The read's own piece sizes, and the lone read's speed kept.**
`models/qfn/qfn_read.cpp:106-119`:

> "generate.cpp's piece: SAGUARO_READ_YIELD_CHUNK at most, beside answers beside_chunk's (512 tokens, about a
> second)."

```cpp
int64_t ReadPath::turn_chunk() const {
    if (lone_) return prompt.sp.chunk();
    ...
    const int64_t c = std::min(whole, yield_chunk_);
    return share_ >= 0 ? strata::program::beside_chunk(c, 0.0) : c;
}
int64_t ReadPath::chunk() const { return prompt.sp.chunk() * 8; }
int64_t ReadPath::lone_read() const { return st_.stages.empty() ? 0 : std::max<int64_t>(chunk(), 262144); }
```

`SAGUARO_READ_YIELD` (`generate.cpp:9500-9504`): "the reads beside the slots go in pieces of at most
SAGUARO_READ_YIELD_CHUNK tokens (2048), the read with the least left first (one not fed for
SAGUARO_READ_YIELD_STARVE_S, 20, goes first); at a piece boundary they yield to a waiting text request`.
`SAGUARO_BATCH_DECODE_SHARE` (`generate.cpp:16377ff`): decoding gets up to this share of the read's time (0.5; 1.0 on
Metal). The family's smallest-good-chunk declarations: `beside_chunk`'s floor 512 (`batch_read.hpp:40`, the GLM
`SAGUARO_GLM_PREFILL_MIN_CHUNKS`'s 512), the turns' floor 1024 (`read_turns.hpp:24`), and
`qfn_host_engine.cpp:263-266` (Metal-only, `#if defined(SAGUARO_GPU_METAL)`):
`read_turn_least() = max(1024, sp.chunk())`; on CUDA qfn takes Model's default 1024 (`model.hpp:582`), and its
`beside_least` stays the host's 512 - the wiring at `host_main.cpp:1298` is turn families && `!reads_beside()` only.

### What the host already has (runtime/sched), family by family

`runtime/sched/src/host_loop.cpp:500-510` - the chunk a read takes today:

```cpp
int64_t HostLoop::read_chunk() const {
    const int64_t kFloor = cfg_.beside_least;
    constexpr int64_t kPass = 256;   // (a wide read's pass: a part of one costs as much)
    if (!decoding()) return cfg_.chunk;
    if (reads_beside()) {
        const auto n = std::count_if(...);   // reading rows
        return n > 1 && m_.reads_together() < 2 ? std::min<int64_t>(cfg_.chunk, cfg_.read_turn) : cfg_.chunk;
    }
    const int64_t by_time = read_rate_ > 0 ? (int64_t) (read_rate_ * cfg_.beside_ms) / kPass * kPass : kFloor;
    return std::min<int64_t>(cfg_.chunk, std::max(kFloor, by_time));
}
```

So the host ALREADY sizes a chunk by time - `read_rate_ * beside_ms`, floored at `beside_least` (512 by default; the
turn families' 1024 is wired at `host_main.cpp:1299`, below), rounded to
`kPass` (256) - but only for a family that reads in turns (`read_turn_ms() > 0`, `host_loop.hpp:69`: "0: a call of
about beside_ms ... then one step"), and only when something DECODES (`!decoding()` at :502 returns the full chunk;
a waiting prompt alone does not shrink it - that is exactly the P40 gap: the chat is queued, nothing decodes yet, and
the read takes its whole chunk). It does NOT do it for the `reads_beside` families (Qwen's path returns
`cfg_.chunk`, :506), because QFN's engine caps its own pieces internally ((a) above).

The rest of the machinery, all in `host_loop.cpp` unless noted:

- `read_rate_` - the read's own measured rate, prompt tokens per ms, EMA 0.5, measured only for chunks >= 512
  ("a short one's fixed cost says little"), `:1087-1091`. It is measured on the synchronous `prefill` path only; the
  `reads_beside && decoding` path (`:1081-1086`) returns before the measurement, so for a beside-reading family it
  stays 0 until a non-decoding read. Unmeasured (0) falls to `kFloor` today; QFN substitutes its own 512 tok/s
  default inside `beside_chunk` instead.
- `decode_due_ms_` - `:407, :487, :494`: after a read beside decoding rows, the answers are owed
  `cfg_.decode_share * ms` of decode time; no further read goes until it is spent ("the read waits it out").
- `read_order_` - `:441-457`: reading rows sorted starved-first (least fed for `read_starve_s` 20 s), then least
  left, then oldest; `starved_part_ = cfg_.read_turn` (2048) when a starved read shares a multi-row call.
- Lone-first path - `:459-471`: with several reads, nothing decoding and `reads_yield`, ONE read goes alone first
  (`lone_seq_`), `decode_due_ms_ = 0` after it - "it answers while the others are read".
- `read_ready` - `:966-969`: `n = min(lone ? max(read_chunk(), cfg_.lone_chunk) : read_chunk(), upto - pos)` - the
  lone read takes the MAX with `lone_chunk`, so a lone read can never be shrunk by this code.
- `yield_` - `:254, :999, :1040`: `ctx.yield = m_.reads_yield() ? &yield_ : nullptr`; a new submission sets
  `yield_` so a family that yields ends its call at the next chunk boundary. `read_join` (read-join-144,
  `host_loop.hpp:75-79`, env `SAGUARO_HOST_READ_JOIN`, `host_main.cpp:1329-1336`) lets a prompt that arrives mid-read
  JOIN the running read's next call when the family reads together (`reads_together() > 1`).
- `HostConfig` (`host_loop.hpp:64-79`): `chunk = 512` default (host_main overrides from the model/window),
  `lone_chunk`, `decode_share`, `beside_ms = 1000`, `beside_least = 512`, `read_turn = 2048`, `read_starve_s = 20`,
  `read_alone_over = 2048`, `read_join = false`.
- Wiring in `app/model_host/host_main.cpp:1297-1299`: `hc.decode_share` from `--decode-share` or
  `reads_beside() ? 1 : 0`; and for a turn family `if (turn = model->read_turn_ms()) > 0 && !reads_beside() →
  hc.beside_ms = turn, hc.decode_share = 1, hc.beside_least = model->read_turn_least()`. So the host's by-time
  sizing is driven by the FAMILY's `read_turn_ms()`/`read_turn_least()` today.

### Family by family - what each says today

| family | reads_beside | read_turn_ms | reads_yield | reads_together | smallest-good-chunk declarations |
|---|---|---|---|---|---|
| qfn | engine's (`qfn_host_engine.cpp:261`) | engine's (`:262`) | via engine | engine's (`:285`, >1 when beside) | floor 512 / turns 1024 / `read_turn_least = max(1024, sp.chunk)` (`:263-266`, **Metal-only** - on CUDA qfn takes Model's default 1024); caps its own pieces (generate.cpp:16973+) |
| ling | false (`ling_host.cu:457-460`: "a read and a step cannot run at once") | `read_turn_ms_env()`, default 1000 (`ling_host.cu:151`, `ling_spec.hpp:65-68`, env `SAGUARO_LING_READ_TURN_MS`) | true (`:453`, yields at `:253`) | 1 | `read_turn_least`'s 1024 (the default, wired into `beside_least` at `host_main.cpp:1299`) |
| ik2 | false | 1000 (`ik2_model.hpp:52`) | true (`:59`) | 1 | `read_turn_least`'s 1024 (the default, wired). `models/ik2/ik2_spec.hpp` is being edited by ik2-room-144 - NOT touched here; ik2 needs only a `read_chunk_least()` number if its smallest good chunk is above 1024 (today it declares none and takes 1024) |
| glm | engine's (`glm_model.cpp:34` false, `:396` bound) | 0 | true (`glm_model.hpp:52`) | 1 | engine's `SAGUARO_GLM_PREFILL_MIN_CHUNKS` / `SAGUARO_GLM_PREFILL_BESIDE` 1024 (`src/core/glm_prefill.cu:4589-4665`) |
| glimmer | bound && graphs && no held (`glm_model.cpp:2703`, `:2962`) | 0 | true (`glm_model.hpp:82`) | 1 | `read_chunk() = 4096` (`glm_model.cpp:3033`) |
| hy4 | false (`hy4_family.cpp:30`) | 0 | true (`hy4_family.hpp:44`) | 1 | `read_chunk() = kChunk` (`hy4_family.cpp:69`) |
| ds4 | false | 0 | bound (`ds4_runtime.cpp:473`) | 1 | host's 512 |
| mm3 | engine && stages (`mm3_runtime.cpp:341`) | 0 | engine (`:246`) | 1 | host's 512 |
| nemochonk | false | 0 | true (`nc_model.hpp:211`) | 1 | `read_chunk() = max_chunk * 4` (`nc_model.hpp:206`) |

Only QFN overrides `read_turn_least` - and only on Metal (`qfn_host_engine.cpp:263-266`,
`#if defined(SAGUARO_GPU_METAL)`); on CUDA qfn takes Model's default 1024 (`model.hpp:582`), as the turn families
(ling, ik2) do - wired into `beside_least` at `host_main.cpp:1299` (turn families && `!reads_beside()` only, so
qfn's `beside_least` stays the host's 512 either way); the families with `read_turn_ms() = 0` take the HostConfig
default 512. No family declares a "smallest good chunk" for the HOST's by-time sizing beyond that.

### The gap this plan closes

1. A queued chat while a long read runs with NOTHING decoding: `read_chunk()` returns the full `cfg_.chunk`
   (`host_loop.cpp:502`) - the P40's 3.94 s first word. QFN's rule ((a)) caps beside ANY live answer or waiting
   request, not only decoding rows.
2. The `reads_beside` families (Qwen on CUDA): the host's by-time path is skipped (`:504-507`); only QFN's internal
   cap covers it, and only when the engine is the one reading. The host should apply the same rule in shared code.
3. A family's "smallest good chunk" is only expressible today through `read_turn_least` (turn families) or not at
   all; step 2 gives every family one number to declare.

## Step 2 - the host sizes a read's next chunk by time when somebody waits or answers (commit `cf0047a985`)

Behind `SAGUARO_HOST_READ_WAIT_CHUNK=1` (`HostConfig::read_wait_chunk`, `host_loop.hpp:94`, off by default; the env
switch and its one load line at `host_main.cpp:1334-1343`, beside `SAGUARO_HOST_READ_JOIN` - the `app/` tree needs no
`env_reads_allow`/`SETTINGS` row, the precedent; `check_env_ban` 3204 reads all in the allowlist,
`gen_env_switch_table --check` clean - its scan is `src/engines/models/qfn/runtime/mem`).

The shared code does the sizing; the family only declares the sizes it can take:

- `Model::read_chunk_least()` (`model.hpp:583-588`, default 0 = the host's own floor): the fewest tokens a family's
  reads can take when sized by time. QFN's floors are quoted in the comment (512 beside answers, `max(1024, sp.chunk)`
  for its turns). No family declares one today - Qwen's 512 is the host's `beside_least` default, ling/ik2's 1024
  arrives through `read_turn_least` (`host_main.cpp:1299` wires it) - so nothing changes until a family wants a
  stronger floor. **ik2** (Inkling): `models/ik2/ik2_spec.hpp` not touched (ik2-room-144 edits it); ik2 needs only a
  `read_chunk_least()` number in `ik2_model.hpp` if its smallest good chunk is above the host's floors - today it
  takes the 1024 its `read_turn_ms() = 1000` already wires.
- The named constants (`host_loop.hpp:48-57`): `kReadWaitChunkMs = 1000.0` (QFN's `kBesideChunkBudgetMs`; a family
  that declares `read_turn_ms()` sizes to that instead - `HostConfig::beside_ms`) and
  `kReadWaitUnmeasuredTokensPerMs = 0.512` (512 tok/s, QFN's `kBesideUnmeasuredTokensPerS` - "under the slowest rate
  the gate's hosts measured") until `read_rate_` is measured.
- `read_chunk()` (`host_loop.cpp:500-518`): with the switch on and somebody waits or answers - `decoding() ||
  !queue_.empty() || reading_rows > 1` - the chunk is `read_wait_chunk()`; otherwise the old code paths, byte for
  byte (`reading_rows` replaces the `reads_beside` branch's inline count, same predicate). `queue_` is this thread's
  after `drain()`; a request that arrives mid-step is seen at the next step's drain, a chunk from now.
- `read_wait_chunk()` (`host_loop.cpp:526-533`): `min(cfg_.chunk, max(max(beside_least, read_chunk_least()),
  by_time))`, `by_time = rate * target_ms / 256 * 256`, `rate = read_rate_` measured (EMA 0.5, chunks >= 512,
  `read_one` `:1111-1114`) or the unmeasured default. The whole chunk again when nobody is there, and the lone path
  keeps `read_ready`'s `max(read_chunk(), lone_chunk)` (`:992`) - **a lone read does not lose a token of speed**.
  (`read_join`'s multi-row parts are sized by `read_turn`, not `read_chunk` - untouched; join is its own switch.)

### The toy: the plan's four shapes and the addendum's fifth, both seats (`host_loop_test.cpp:4177-4306`, `read_wait_cases`)

The read ends are the chunk ends (`ev.s[slot].read`); the reply-start checkpoint splits the last token off every
prompt, so a 1024-prompt read ends `.., 1023, 1024`. Chunk 1024, max_cells 2048, the switch the only difference:

| shape | switch off | switch on |
|---|---|---|
| a waiting prompt (rows=1, the short queued while the long read goes) | `1023 1024` (the whole chunk - the P40's wait) | `512 1023 1024` (about a second: 512 at the unmeasured rate's default) |
| a running answer (a 20-token chat decoding 300; a 1024 read beside it) | `512 1023 1024` (the floor, as `beside_cases` pins) | `512 1023 1024` - the same: the switch keeps the guarantee, the answer goes on |
| both gone (the lone read) | `1023 1024` | `1023 1024` - the whole chunk, the lone read's speed kept |
| two long reads at once (rows=2, `faults().read_hold_ms = 600`) | `1023 1024` both | s0 `512 1023 1024`, s1 `768 1023 1024` - s1's chunk from s0's **measured** rate: a 512-token read took 600 ms -> 0.853 tok/ms -> 768, not the unmeasured default's 512 |
| the short one arrives mid-read (the addendum's shape; fix pass, rows=2, max_cells 4096, a 2048 read, `read_hold_ms = 1200`) | `1024 2047 2048` - the read already under way keeps whole chunks while nothing decodes | `1024 1792 2047 2048` - the chunk that starts after the arrival is 768 (0.853 tok/ms x 1000 ms, rounded to 256): item 2's "also when the read has already begun". The short one's first read call follows two of the long read's chunk ends both ways - the row order (the plain toy declares no `reads_yield`, as the measured build's ik2 did): the 16.8 s shape, "find out why" below |

`toy_family`'s new knob `Faults::read_hold_ms` (sleeps a prefill of >= 512 tokens - the host's measurement
threshold - so the read's own measured rate is slow enough for the by-time sizing to bite; the `join_hold_ms`
precedent). `host_loop_test` OK on both seats - the whole suite, no regression.

### Builds owed and done (no card, no GPU)

- CPU: `host_loop_test` (the plan's toy module) - built and run, both seats.
- CUDA (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `-j 6`): `ling_model` - `ling_host.cu` over the new
  vtable, 107/107 clean - and `host_loop_test` (`saguaro_host`: `host_loop.cpp`, `host_main.cpp`), clean.
- HIP syntax, the branch-changed files only (`scratch/hip_changed_145.py`: the tool's own `prepare`/`run_configure`
  once, `-fsyntax-only` on the database entries whose sources the branch changes): `host_loop.cpp` and
  `host_main.cpp`, 2 of 2 clean for gfx1201. The tool's configure runs with `MAYA_BUILD_TESTS=OFF`, so the test
  sources have no entry; the changed headers ride through the changed sources that include them, and the `.cu` side
  of the header change is the CUDA build above. No HIP part in any model target was touched.

## Step 3 - the answers beside it: the model with the P40's figures, and the card commands

The switch stays **off until measured** (`read_wait_chunk = false`; the load line says so). The model below is the
prediction the card run grades; every figure traces to `ref/p40-ling-parallel2.txt`, the PLAN header, or the
manager's 12-28 addendum (PLAN:15-19).

### The measured facts (P40, 12-28)

- Ling's long read: 29565 tokens, first word 91.68 s -> ~322 tok/s whole (PLAN: 2048-token chunks at ~310 tok/s).
- A 29-token chat sent 2 s into that read: first word **3.94 s**, then 120 tokens at **15.1 tok/s**; the read beside
  it: first word 95.45 s, 30 tokens at 23.2 tok/s.
- A chat alone: 35.5-36.3 tok/s, first word 0.07-0.50 s. Two chats: 18.4/18.1 tok/s.
- Inkling (ik2) - the manager's 12-28 addendum (PLAN:16-19), measured on the ik2-room-144 merge state: 4096-token
  chunks (24.4K: 61.8 s -> ~395 tok/s whole, a chunk of about 10 s), the same chat sent 2 s into that read waited
  **16.8 s** for its first word and wrote at **8.2 tok/s** (with 2048-token chunks: 5.9 s / 14.7 tok/s). The
  addendum's own words: "the waiting prompt goes in at the next chunk's end, not the one after (16.8 s is more than
  one chunk of about 10 s: find out why)" - answered in "Why 16.8 s is more than one chunk" below.

### How long the answers stand still between two chunks, and the wait for a new chat

The slot gives a window only between chunks (the report's step 1 (a)): whatever waits - a running answer's next
token, a chat's first word - waits for the **remainder of the current chunk**, provided the host's ordering puts the
waiting prompt ahead of the long read's rest (host-late-prompt-144's `reads_yield` sort, in the base; the measured
build had none for ik2 - see below). Arrival uniform inside a chunk, the mean wait is half a chunk and the worst a
whole one:

| | chunk | chunk time | chat's first word (mean / worst) | a running answer's stall (mean / worst) |
|---|---|---|---|---|
| Ling, switch off | 2048 @ ~310 tok/s | 6.6 s | 3.3 / 6.6 s (measured 3.94) | 3.3 / 6.6 s |
| Inkling, switch off - the measured build (no ordering for ik2) | 4096 @ ~395 tok/s | ~10.4 s | the remainder PLUS one whole chunk: measured **16.8 s** (sent 2 s in) | ~10.4 s |
| Inkling, switch off - this branch (the ordering on) | 4096 @ ~395 tok/s | ~10.4 s | 5.2 / 10.4 s | 5.2 / 10.4 s |
| Ling, switch on | 1024 (the floor: `read_turn_least`, wired) | 3.3 s | **1.7 / 3.3 s** | 1.7 / 3.3 s |
| Inkling, switch on | 1024 (the floor) | 2.6 s | **1.3 / 2.6 s** | 1.3 / 2.6 s |
| Qwen/QFN, switch on | 512 (the host's floor; the engine caps itself to ~1 s inside, `generate.cpp:16963`) | 1.6 s | ~1.7 s | ~1.7 s |

The chunk a read takes with the switch on is `min(whole, max(floor, ~1 s of its own rate))`: at ~310-395 tok/s the
by-time size is 310-395 -> 256 after the `kPass` rounding, **below both families' 1024 floors** - so Ling and Inkling
read in 1024-token chunks (~3.3 / ~2.6 s), not a literal second. That is the plan's own bound ("never below the
family's smallest good chunk"): the floors exist because a smaller chunk pays the pass over the streamed experts too
often (`read_turns.hpp:24`, `kChunkFloor` 1024; QFN's beside floor is 512, `batch_read.hpp:40`). The wait halves
(Ling) to a quarter (Inkling) for every chunk that starts after the arrival; a Qwen read was already capped by its
engine, the host's switch is the same rule on the outside.

### Why 16.8 s is more than one chunk (the addendum's "find out why")

The addendum measured 16.8 s on the ik2-room-144 merge state. That build had **no host ordering for ik2**: the
`reads_yield` declaration that makes the host sort the reading rows so a late short prompt goes ahead of the long
read's rest came from host-late-prompt-144 (`035354be0f`, 12-28 19:31), which is **not** an ancestor of the
ik2-room-144 tip (`6ff8ee74e7`, 22:44 - its `ik2_model.hpp` carries no `reads_yield`; verified in git). This
branch's base (`50c222fd6d`) does carry it. Without the ordering the 16.8 s follows step by step:

1. A request that arrives mid-step is seen at the NEXT step's drain (`host_loop.cpp:507-508`): the chat, sent 2 s
   into the read, is taken at the drain of the step that begins when the chunk under way returns.
2. At that step `admit()` runs before `read_rows()` (`host_loop.cpp:394` vs `:399`), but the `read_order_` sort
   (`host_loop.cpp:445-457`) runs only `if (decoding() || m_.reads_yield())` - neither holds for the measured
   build - so the rows stay in ROW order: the long read (row 0) before the chat (row 1). And the loop does not
   return between reading rows (`host_loop.cpp:496` needs `reads_yield`): the long read's next WHOLE 4096-token
   chunk runs before the chat's read.
3. The chat's first token is emitted at the end of its own read (`read_ended` - the first token comes from the
   read's last logits; no extra window), so its first word lands at the end of the chunk AFTER next: the wait =
   the remainder of the chunk under way PLUS one whole chunk = two chunk times minus the 2 s the chat was sent in.
   At the addendum's "about 10 s" chunk that is ~18 s; the measured **16.8 s** puts the pure chunk at ~9.4 s - the
   run's 24.4K/61.8 s average (~10.4 s a chunk) carries the read's own answer and per-chunk overhead beyond the
   six chunks. "More than one chunk of about 10 s" precisely because the prompt went in at the chunk after next;
   the card run's per-chunk timing lines (arm A) pin the chunk time and which chunk the first word lands at.
4. The chunk under way cannot be cut short on Inkling: the engine reads only its stop flag between passes
   (`ik2_hosted_call.hpp:103-114`), and `ReadCtx::yield` is deliberately NOT wired into ik2 - a call ended with
   done 0 would be read as a cancel (`ik2_model.hpp:52-59`, host-late-prompt-144). Contrast Ling: its engine reads
   the yield at block boundaries with a one-block guard (`ling_host_seam.hpp:47-51`), so a Ling read CAN be cut at
   the next block when the request arrives - its measured wait (3.94 s) is under one 6.6 s chunk, Inkling's runs
   the whole remainder.
5. With the base's ordering the same case goes in at the next chunk's end - the addendum's requirement: the sort
   puts the chat (least left / starved first) ahead of the long read's rest, the loop returns before the long
   read's next chunk (`host_loop.cpp:496`), and the first word lands at the end of the chunk under way (the wait =
   its remainder, at most one chunk). Pinned by `late_prompt_case` (the short one's read is the next call,
   `order[0] == 1`).
6. The toy reproduces the measured shape: `read_wait_cases`'s fifth case (added in the fix pass) submits the short
   prompt AFTER the read has begun, on a family that declares no `reads_yield` - as the measured build's ik2 did:
   the short one's first read call follows TWO of the long read's chunk ends (the one under way, then the one that
   ran before its read), both switch states. With the switch on, the chunk that starts after the arrival is sized
   by time - the long read's chunks `1024 1792 2047 2048` against the whole `1024 2047 2048` (768 = 0.853 tok/ms
   x 1000 ms, rounded to 256) - item 2's "also when the read has already begun" (`host_loop.cpp:511`'s per-chunk
   consult).
7. What the switch adds on top of the ordering: from the moment somebody waits or answers, the read's NEXT chunk is
   about a second of its own rate (floor: the family's 1024) - so the remainder itself shrinks for every chunk
   that starts after the arrival. A chunk already under way keeps its size (the full chunk while nobody else is
   there - the addendum's own rule): a chat sent 2 s into the read still waits the whole first chunk's remainder;
   the switch's mark is on every chunk after that, and on the answers running beside them.

### The total read time

The tokens are fixed; only the chunk boundaries multiply. A 29565-token read: Ling 15 chunks of 2048 -> 29 of 1024
(**+14 boundaries**); Inkling 8 of 4096 -> 29 of 1024 (**+21**). Each boundary costs the chunk's fixed cost `c`
(the per-chunk overhead the P40 log does not separate - 91.68 s includes all of it), so the read grows by `14c` /
`21c`:

| c | Ling (91.7 s) | Inkling (~75 s at the addendum's ~395 tok/s) |
|---|---|---|
| 20 ms | +0.3 s (+0.3%) | +0.4 s (+0.6%) |
| 50 ms | +0.7 s (+0.8%) | +1.1 s (+1.4%) |
| 100 ms | +1.4 s (+1.5%) | +2.1 s (+2.8%) |

The floors cap the boundary count at 29565/1024 ~ 29 - that is what keeps the growth bounded. A **lone read** (nobody
waiting, nothing answering) takes the whole chunk as before - the CPU test pins it (`1023 1024` both ways) - so its
total time is unchanged by construction; the growth above is only for reads that run beside waiting/answers, where
the wait saved (seconds) dwarfs the boundary cost (fractions of a second).

### The answer's throughput beside the read

Unchanged by construction: Ling's `decode_share = 1` (`host_main.cpp:1299`, turn family) owes the answers
`decode_share * ms` of decode after each read chunk (`decode_due_ms_`, `host_loop.cpp:494`) - the read:answer time
ratio is 1:1 whatever the chunk size; the switch changes the granularity (the answer's stalls), not the share. The
measured 15.1 tok/s beside the read (Ling) should stay ~15 (the two-chats 18.4 is the both-answers ceiling); on
Inkling the addendum's baseline is **8.2 tok/s** beside the 4096-chunk read (14.7 with 2048-token chunks - the drop
tracks the chunk doubling, fewer windows per read-second, not this switch). The card run confirms no regression
against those figures.

### The card commands (left to the manager; nothing here touches a GPU)

Build the setup's own CUDA line for the P40 (sm_61 needs a CUDA 12.x toolkit - `tools/build.py` probes):
`python3 tools/build.py --backend cuda --arch 61 <build dir>`, then the model host with the Ling pack over the
`ref/p40-ling-parallel2.txt` schedule ("read" alone; "read again" with the chat sent 2 s in; "two" chats), once per
arm - and the same schedule with the ik2 (Inkling) pack, once per arm. The corrected baselines: the addendum's
**16.8 s / 8.2 tok/s** on Inkling (PLAN:17-18 - the ik2-room-144 build, no ordering for ik2) and **5.9 s / 14.7
tok/s** with 2048-token chunks; Ling's 3.94 s / 15.1 tok/s (ref log).

- **Arm A (switch off - the reference):**
  - Ling: reproduces the log: the read's first word ~91.7 s; the chat's first word ~3.9 s; the chat ~15 tok/s
    beside it.
  - Inkling: the addendum's case - a 24.4K read (4096-token chunks, ~10.4 s at the run's rate), a chat sent 2 s
    into it. The addendum measured **16.8 s** on the pre-ordering build (the chunk after next - "find out why"
    above). This branch's base carries host-late-prompt-144's ordering, so arm A's chat goes in at the END of the
    chunk under way: first word ~ the remainder of that chunk (<= ~10.4 s; ~8.4 s at a 2 s-in send), the wait
    inside one chunk; ~8.2 tok/s beside the read. If the run shows ~16.8 s, the build predates the ordering
    (`reads_yield` in `ik2_model.hpp`) - rebuild before grading arm B. The per-chunk timing lines pin the chunk
    time and which chunk the first word lands at.
- **Arm B (`SAGUARO_HOST_READ_WAIT_CHUNK=1`):** the load line once - `[host] SAGUARO_HOST_READ_WAIT_CHUNK is on: a
  read's next chunk is about a second of the read's own rate while somebody waits or answers ...`; then, against
  the model above:
  1. a chat sent 2 s into the read still waits the WHOLE first chunk's remainder (the chunk under way started when
     nobody waited - the addendum's own "the full chunk while nobody else is there"): Ling ~3.9 s as arm A, Inkling
     ~8.4 s as arm A; the switch's first-word mark is on a chat sent during a SIZED chunk
     (after the read has run a while): **~1.7-2.5 s** (Ling) / **~1.3-2 s** (Inkling), against up to one whole
     chunk (6.6 / 10.4 s) in arm A;
  2. the read's first word ~91.7-93 s (Ling) - the total read time inside the +1.5% bound (a lone-read run first:
     its first word must not move at all - `c` is measured by the delta, or by the per-chunk timing lines);
  3. the chat's tok/s beside the read ~15 (Ling) / ~8.2 (Inkling) - no regression against the corrected baselines;
  4. a running answer's longest stall between two read chunks ~3.3 s (Ling) / ~2.6 s (Inkling), against ~6.6 /
     ~10.4 s in arm A (the BRP/BRA line gaps);
  5. **the RX 9070 XT (gfx1201) arm** - the addendum's own case (PLAN:19): a chat sent 2 s into a ~950 tok/s read
     measured 2.9 s first word and 16 tok/s beside it. The switch is host code (`runtime/sched`), card-independent:
     the same rule applies on gfx1201, and so does the ordering. Arm A: the chat goes in at the end of the chunk
     under way (~2.3-2.9 s at a 2 s-in send, a 4096 chunk being ~4.3 s at ~950 tok/s), 16 tok/s beside it. Arm B:
     the chunks after the arrival are 1024 (~1.1 s): a running answer's stall ~1.1 s, a chat during a sized chunk
     ~0.5-1.1 s. Build: `python3 tools/build.py --backend hip --arch gfx1201 <build dir>` (the setup's HIP line).
- **Keep/drop - graded against the corrected baselines** (Inkling 16.8 s / 8.2 tok/s; 9070 XT 2.9 s / 16 tok/s;
  Ling 3.94 s / 15.1 tok/s): keep the switch on only if the wait drops by at least half against the baseline and
  the read's total and the answer's throughput do not regress (items 2./3.); otherwise it stays off - which is its
  default. Note for the grading: on this branch the ordering alone brings the first chat inside one chunk (Inkling
  ~8.4 s against the pre-ordering 16.8 s) - the switch's own contribution is the sized chunks after the arrival
  (items 1./4./5.: the running answer's stall and later arrivals), so grade the switch on those, with the
  baseline-relative drop as the headline.

Qwen's own cap (`generate.cpp:16963`, on by default with CUDA) is untouched by this switch; a Qwen card run with
both on must show the same chunk sizes as arm A's engine cap alone (the host's outer cap is the same rule).