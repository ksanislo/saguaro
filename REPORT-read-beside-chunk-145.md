# REPORT-read-beside-chunk-145: a chat that comes during another's long read waits a second, not four to six

Base `50c222fd6d` (branch `saguaro/q1-read-beside-chunk-145`). PLAN-read-beside-chunk-145.md; ref/RULES.md binds.
Measured 12-28 on a Tesla P40 (ref/p40-ling-parallel2.txt): a 29-token prompt sent 2 s into a 29565-token read got its
first word after 3.94 s and wrote at 15.1 tok/s; the read itself took 95.45 s to its first word. The wait is one read
chunk - Ling's 2048-token chunk at ~310 tok/s is 6.6 s of read, and the host hands the whole chunk to the read before
the chat's first window. The same shape on Inkling (4096 at ~350 tok/s) waited 5.9 s (PLAN header).

## Step 1 - the reference (saguaro-qfn) and what the host already has

### saguaro-qfn bounds it three ways, all quoted

**(a) The chunk beside running answers, sized by TIME - the exact rule this plan asks the host for.**
`engines/qfn/include/saguaro_qfn/program/batch_read.hpp:44-56`:

> "PLAN gate-read-stall (b), MANAGER FINDING 12-08 13:20): the real 3.2 s gap of the 1.3.5 gate was one 16K prompt
> chunk read beside live slots - the slots get a window only between chunks, so one chunk must stay under ~1 s at the
> host's measured read rate (the GLM precedent: SAGUARO_GLM_PREFILL_BESIDE's 1024-token chunks beside running
> conversations). `tokens_per_s` the host's measured prompt-read rate (<= 0: unmeasured - the conservative default
> stands in, under the slowest rate the gate's hosts measured); `budget_ms` what one chunk may take (~1 s); `floor` the
> smallest chunk (a chunk under it trades its fixed cost for decode gaps - SAGUARO_GLM_PREFILL_MIN_CHUNKS' 512).
> Returns the chunk the read takes: never above `chunk` (a solo read's big chunk stands), never under `floor`."

with the named constants at `batch_read.hpp:51-53`:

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
SAGUARO_READ_YIELD_STARVE_S, 20, goes first); at a piece boundary they yield to a waiting text request".
`SAGUARO_BATCH_DECODE_SHARE` (`generate.cpp:16377ff`): decoding gets up to this share of the read's time (0.5; 1.0 on
Metal). The family's smallest-good-chunk declarations: `beside_chunk`'s floor 512 (`batch_read.hpp:52`, the GLM
`SAGUARO_GLM_PREFILL_MIN_CHUNKS`'s 512), the turns' floor 1024 (`read_turns.hpp:24`), and
`qfn_host_engine.cpp:265`: `read_turn_least() = max(1024, sp.chunk())`.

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

So the host ALREADY sizes a chunk by time - `read_rate_ * beside_ms`, floored at `beside_least` (512), rounded to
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
| qfn | engine's (`qfn_host_engine.cpp:261`) | engine's (`:262`) | via engine | engine's (`:285`, >1 when beside) | floor 512 / turns 1024 / `read_turn_least = max(1024, sp.chunk)` (`:265`); caps its own pieces (generate.cpp:16973+) |
| ling | false (`ling_host.cu:457-460`: "a read and a step cannot run at once") | `read_turn_ms_env()`, default 1000 (`ling_host.cu:151`, `ling_spec.hpp:65-68`, env `SAGUARO_LING_READ_TURN_MS`) | true (`:453`, yields at `:253`) | 1 | host's `beside_least` 512 |
| ik2 | false | 1000 (`ik2_model.hpp:52`) | true (`:59`) | 1 | host's 512. `models/ik2/ik2_spec.hpp` is being edited by ik2-room-144 - NOT touched here; ik2 needs only a "smallest good chunk" number if the host's 512 floor is below it (today it declares none and takes the host's 512) |
| glm | engine's (`glm_model.cpp:34` false, `:396` bound) | 0 | true (`glm_model.hpp:52`) | 1 | engine's `SAGUARO_GLM_PREFILL_MIN_CHUNKS` / `SAGUARO_GLM_PREFILL_BESIDE` 1024 (`src/core/glm_prefill.cu:4589-4665`) |
| glimmer | bound && graphs && no held (`glm_model.cpp:2703`, `:2962`) | 0 | true (`glm_model.hpp:82`) | 1 | `read_chunk() = 4096` (`glm_model.cpp:3033`) |
| hy4 | false (`hy4_family.cpp:30`) | 0 | true (`hy4_family.hpp:44`) | 1 | `read_chunk() = kChunk` (`hy4_family.cpp:69`) |
| ds4 | false | 0 | bound (`ds4_runtime.cpp:473`) | 1 | host's 512 |
| mm3 | engine && stages (`mm3_runtime.cpp:341`) | 0 | engine (`:246`) | 1 | host's 512 |
| nemochonk | false | 0 | true (`nc_model.hpp:211`) | 1 | `read_chunk() = max_chunk * 4` (`nc_model.hpp:206`) |

Only QFN overrides `read_turn_least` (`model.hpp:582` default 1024); the turn families (ling, ik2) take the host's
`beside_least = 512` today. No family declares a "smallest good chunk" for the HOST's by-time sizing beyond that.

### The gap this plan closes

1. A queued chat while a long read runs with NOTHING decoding: `read_chunk()` returns the full `cfg_.chunk`
   (`host_loop.cpp:502`) - the P40's 3.94 s first word. QFN's rule ((a)) caps beside ANY live answer or waiting
   request, not only decoding rows.
2. The `reads_beside` families (Qwen on CUDA): the host's by-time path is skipped (`:504-507`); only QFN's internal
   cap covers it, and only when the engine is the one reading. The host should apply the same rule in shared code.
3. A family's "smallest good chunk" is only expressible today through `read_turn_least` (turn families) or not at
   all; step 2 gives every family one number to declare.

## Step 2 - (pending)

## Step 3 - (pending)