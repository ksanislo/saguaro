// models/ds4/tests/ds4_giveway_test.cpp - the seat's give-way (DS4_HOST_GIVE_WAY unit 2) over a fake engine:
// give_way()'s / take_back()'s contract - the engine's card answered only, CacheRoom first then the engine's
// experts on the give, the engine's experts first then CacheRoom on the take, the bytes accounted for - and that
// both run under the engine's mutex (Impl::engine_mu, ds4-pictures-144 unit 6), the gap
// docs/design/DS4-ON-HOST.md "The mutex, and the gap beside it" names closed (ds4-elastic-arena-145 step 3).
// The engine's objects are the model host's (models/ds4/CMakeLists.txt), so the test compiles the seat
// (ds4_runtime.cpp, its tower ds4_tower.cpp) over a fake maya::ds4::Model defined here: every method the seat's
// translation unit references, the two the give-way drives recording what they were asked and holding a gate
// while it stands - two entries into the engine at once can only mean a call that did not take engine_mu.
// CacheRoom's own arithmetic is ds4_pack_test's; the room here is the unbound one (slot 0: give/take answer 0),
// the seat's state before bind() and after a refused one.  The pair's card test - the give-way's switch measured
// with a picture chat beside it (DS4-ON-HOST.md) - is owed when the switch is measured; what that run adds over
// this test is the real engine's streams and the encode's borrow, not the seat's ordering or its mutex.
// CPU only: no GPU, no engine.
#include "ds4/ds4_runtime.hpp"

#include "ds4_model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace saguaro::model;
using namespace saguaro::model::ds4;

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

// --------------------------------------------------------------------------- the fake engine's observable state

namespace {

// What the seat's give-way reached.  `gate` > 0 holds host_give/host_take inside the engine section, so a call
// that did not take the seat's mutex shows as two `inside` at once; the accounting fields record the bytes and
// the card each call was asked for and what it answered.
std::mutex g_m;
std::condition_variable g_cv;
int g_gate = 0;
int g_inside = 0;
int g_max_inside = 0;
int g_calls = 0;
uint64_t g_gave = 0, g_took = 0;             // bytes the engine answered
uint64_t g_give_want = 0, g_take_want = 0;   // bytes the seat asked for
int g_give_dev = -1, g_take_dev = -1;
bool g_give_all = true, g_take_all = true;   // false: answer the partial below instead
uint64_t g_give_partial = 0, g_take_partial = 0;

void reset() {
    std::lock_guard<std::mutex> lk(g_m);
    g_gate = 0; g_inside = 0; g_max_inside = 0; g_calls = 0;
    g_gave = g_took = 0; g_give_want = g_take_want = 0; g_give_dev = g_take_dev = -1;
    g_give_all = g_take_all = true; g_give_partial = g_take_partial = 0;
}

void enter() {
    std::lock_guard<std::mutex> lk(g_m);
    ++g_inside;
    ++g_calls;
    if (g_inside > g_max_inside) g_max_inside = g_inside;
}

void hold() {   // the engine section in flight: wait while the gate stands
    std::unique_lock<std::mutex> lk(g_m);
    g_cv.wait(lk, [] { return g_gate == 0; });
}

void leave() {
    std::lock_guard<std::mutex> lk(g_m);
    --g_inside;
}

int in_flight() {
    std::lock_guard<std::mutex> lk(g_m);
    return g_inside;
}

void open() {
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_gate = 0;
    }
    g_cv.notify_all();
}

// The seat under test: a pack that reads as nothing, so the seat is unbound with a why - the give-way's state
// before bind() (CacheRoom's slot 0) and after a refused one.  One card, the engine's device 0.
ModelConfig seat_cfg() {
    ModelConfig cfg;
    cfg.pack = "no-such-pack";
    cfg.devices = {0};
    return cfg;
}

bool await_in_flight(int want, int ms = 2000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (in_flight() != want) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

}  // namespace

// --------------------------------------------------------------------------- the fake engine itself

namespace maya::ds4 {

// The fake's engine has no state of its own: the seat's give-way reaches none of it, and every method the seat's
// translation unit references but the give-way never drives refuses by name (a bind() over this fake fails loudly
// instead of running on).  The Impl the Pimpl's destructor needs, empty: the fake's p_ is always null.
struct Model::Impl {};

Model::Model() = default;
Model::~Model() = default;

bool Model::load(const Options&, std::string& err) { err = "fake engine: no load"; return false; }
bool Model::step(int, bool, std::string& err) { err = "fake engine: no step"; return false; }
bool Model::feed(const int*, int, int, std::string& err, int) { err = "fake engine: no feed"; return false; }
bool Model::draft(int, std::vector<int>&, std::vector<float>&, std::string& err, float, float, int, float, uint64_t,
                  uint64_t, int, float, float, int) { err = "fake engine: no draft"; return false; }
int Model::draft_block() const { return 0; }
int Model::verify_max() const { return 0; }
int Model::prompt_chunk() const { return 0; }
void Model::set_yield(std::function<bool()>) {}
int Model::fed() const { return 0; }
int64_t Model::max_context() const { return 0; }
int Model::dim() const { return 0; }
int Model::seq_count() const { return 0; }
void Model::seq_bind(int) {}
bool Model::seq_attach(int, const HostState&, int64_t, const int32_t*, int, std::string& err) { err = "fake engine: no seq_attach"; return false; }
int Model::seq_tail(int, int32_t*, int) const { return 0; }
HostLayout Model::host_layout() const { return {}; }
Model::HostUse Model::host_use() const { return {}; }
bool Model::host_settle(bool, std::string& err) { err = "fake engine: no host_settle"; return false; }
bool Model::logits_row(int, float*, bool, std::string& err) { err = "fake engine: no logits_row"; return false; }
bool Model::step_multi(const int*, const int*, int, std::string& err) { err = "fake engine: no step_multi"; return false; }
bool Model::step_multi_spec(const int*, const int* const*, const int*, int, std::string& err) { err = "fake engine: no step_multi_spec"; return false; }
bool Model::spec_commit(int, int, std::string& err) { err = "fake engine: no spec_commit"; return false; }
int Model::image_token() const { return -1; }
void Model::set_images(std::vector<Image>) {}
size_t Model::vision_room() const { return 0; }
int Model::vision_device() const { return -1; }
Model::Tiers Model::tiers() const { return {}; }
bool Model::encode_image(const uint8_t*, int, int, std::vector<uint16_t>&, std::string& err) { err = "fake engine: no encode"; return false; }

uint64_t Model::host_give(int dev, uint64_t bytes) {
    enter();
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_give_want += bytes;
        g_give_dev = dev;
    }
    hold();   // the gate: the engine section in flight
    const uint64_t answered = g_give_all ? bytes : std::min<uint64_t>(g_give_partial, bytes);
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_gave += answered;
    }
    leave();
    return answered;
}

uint64_t Model::host_take(int dev, uint64_t bytes) {
    enter();
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_take_want += bytes;
        g_take_dev = dev;
    }
    hold();   // the gate: the engine section in flight
    const uint64_t answered = g_take_all ? bytes : std::min<uint64_t>(g_take_partial, bytes);
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_took += answered;
    }
    leave();
    return answered;
}

void startup_env() {}
void startup_profile(Options&, const char*) {}
void startup_arch_defaults() {}
void startup_reserve(Options&) {}

}  // namespace maya::ds4

// --------------------------------------------------------------------------- the tests

// The give-way answers the engine's card only: another card's give-way moves nothing and touches no engine call,
// and a zero-byte give-way moves nothing either (the room's give covers it; the engine is not asked).  The
// zero-byte take-back is the seat asking the engine with 0 (its answer 0) - pinned as it stands.
static void test_first_card_only() {
    reset();
    Ds4Model m(seat_cfg());
    CHECK(m.give_way(1, 4096) == 0);
    CHECK(m.take_back(1, 4096) == 0);
    CHECK(g_calls == 0);
    CHECK(m.give_way(0, 0) == 0);
    CHECK(g_calls == 0);
    CHECK(m.take_back(0, 0) == 0);
    CHECK(g_calls == 1);   // host_take(0, 0): the engine is asked with 0, answers 0, the room's take is not reached
}

// The give: CacheRoom first (its 0 unbound), the engine's experts for the whole remainder, the answer accounted.
static void test_give_accounting() {
    reset();
    Ds4Model m(seat_cfg());
    CHECK(m.give_way(0, 8192) == 8192);
    CHECK(g_give_dev == 0);
    CHECK(g_give_want == 8192);
    CHECK(g_gave == 8192);
    reset();
    g_give_all = false;
    g_give_partial = 3072;
    CHECK(m.give_way(0, 8192) == 3072);   // what the engine cannot cover is CacheRoom's (0 unbound)
    CHECK(g_give_want == 8192);           // the room's 0 came first: the engine was asked for the whole remainder
}

// The take: the engine's experts first (the whole ask), then CacheRoom for the remainder (its 0 unbound).
static void test_take_accounting() {
    reset();
    Ds4Model m(seat_cfg());
    CHECK(m.take_back(0, 8192) == 8192);
    CHECK(g_take_dev == 0);
    CHECK(g_take_want == 8192);
    CHECK(g_took == 8192);
    reset();
    g_take_all = false;
    g_take_partial = 3072;
    CHECK(m.take_back(0, 8192) == 3072);
    CHECK(g_take_want == 8192);   // the engine was asked for the whole first
}

// The mutex, the gap closed: a give-way in flight holds engine_mu for its whole engine section, so a second
// give-way waits for the mutex - it is not inside the engine (one entry at once) until the first is through.
static void test_give_way_waits_for_the_engine_section() {
    reset();
    Ds4Model m(seat_cfg());
    g_gate = 1;   // the engine section in flight: host_give holds here until the test opens it
    std::atomic<bool> b_done{false};
    std::thread a([&] { m.give_way(0, 8192); });
    CHECK(await_in_flight(1));   // A is inside the fake's host_give, holding engine_mu
    std::thread b([&] { m.give_way(0, 8192); b_done = true; });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(in_flight() == 1);   // B waits for the mutex: a call without it would be inside host_give too
    CHECK(!b_done.load());
    open();
    a.join();
    b.join();
    CHECK(g_max_inside == 1);
    CHECK(g_calls == 2);
    CHECK(g_gave == 16384);
}

// The same mutex over the pair: a take-back's engine section serializes a give-way beside it, as it serializes
// the seat's encoder and every other engine call site.
static void test_take_back_serializes_with_give_way() {
    reset();
    Ds4Model m(seat_cfg());
    g_gate = 1;
    std::atomic<bool> b_done{false};
    std::thread a([&] { m.take_back(0, 8192); });
    CHECK(await_in_flight(1));
    std::thread b([&] { m.give_way(0, 8192); b_done = true; });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(in_flight() == 1);
    CHECK(!b_done.load());
    open();
    a.join();
    b.join();
    CHECK(g_max_inside == 1);
    CHECK(g_took == 8192);
    CHECK(g_gave == 8192);
}

int main() {
    test_first_card_only();
    test_give_accounting();
    test_take_accounting();
    test_give_way_waits_for_the_engine_section();
    test_take_back_serializes_with_give_way();
    if (g_failures != 0) {
        std::fprintf(stderr, "ds4_giveway_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ds4_giveway_test: ok\n");
    return 0;
}