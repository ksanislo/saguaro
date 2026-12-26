// runtime/conv/tests/store_test.cpp - Store::settle's three limits (runtime/conv/src/store.cpp): the
// resident (device) count, the keep count / keep_bytes, and the saved-files count (four times keep).
// Each names the limit it hit, with its value and the present figure; what goes and when is unchanged.
// CPU only: a malloc-backed PartMemory and a fixed part, no GPU, no engine.
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace saguaro;

static int fails = 0;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            ++fails;                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);  \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

namespace {

struct FakeMemory : mem::PartMemory {
    void* alloc(int /*dev*/, size_t bytes) override { return std::calloc(bytes ? bytes : 1, 1); }
    void release(void* p, int /*dev*/) override { std::free(p); }
    bool copy(void* dst, int /*dst_dev*/, const void* src, int /*src_dev*/, size_t bytes) override {
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool device_backed() const override { return false; }
    void mem_info(int /*dev*/, size_t* free_bytes, size_t* total_bytes) override { *free_bytes = 0; *total_bytes = 0; }
    const char* name() const override { return "fake"; }
};

model::ModelSpec spec() {
    model::ModelSpec s;
    s.info.family = "test";
    s.info.name = "store_test";
    model::StatePart p;
    p.name = "fixed";
    p.tiers = model::Tier::vram;
    p.fixed_bytes = 64;
    s.state.push_back(p);
    return s;
}

conv::StoreConfig cfg(const fs::path& dir, int resident, int keep) {
    conv::StoreConfig c;
    c.initial_cells = 16;
    c.max_cells = 64;
    c.resident = resident;
    c.keep = keep;
    c.identity = "store_test";
    if (!dir.empty()) c.dir = dir.string();
    return c;
}

std::vector<conv::Record*> make_records(conv::Store& st, int n) {
    std::vector<conv::Record*> out;
    for (int i = 0; i < n; ++i) {
        std::string err;
        conv::Record* r = st.create(i + 1, err);
        CHECK(r != nullptr, "create");
        if (!r) break;
        r->fed = {i + 1, 100 + i};   // (a distinct history: save() names the file by it)
        out.push_back(r);
    }
    return out;
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Run `f` with stderr redirected to a file under `dir`, then hand back what was said.
template <class F>
std::string capture_stderr(const fs::path& dir, F f) {
#ifndef _WIN32
    const fs::path log = dir / "stderr.log";
    const int saved = ::dup(STDERR_FILENO);
    std::FILE* cap = std::fopen(log.string().c_str(), "w");
    if (saved < 0 || !cap) return "";
    ::dup2(::fileno(cap), STDERR_FILENO);
    f();
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::fclose(cap);
    return read_file(log);
#else
    f();
    return "";
#endif
}

bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() /
                          ("store_test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root);
    fs::create_directories(root);
    FakeMemory mem;
    auto s = spec();

    // resident + keep: 3 device records, resident 1, keep 2 - the oldest parks, the next saves to the file
    {
        const fs::path d = root / "resident_keep";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 1, 2));
        make_records(st, 3);
        const std::string said = capture_stderr(d, [&] { st.settle(); });
        st.wait_io();
        st.service(SIZE_MAX);
        int device = 0, host = 0, file = 0;
        for (conv::Record* r : st.records())
            if (r->tier == conv::Tier::device) ++device;
            else if (r->tier == conv::Tier::host) ++host;
            else ++file;
        CHECK(device == 1 && host == 1 && file == 1, "resident/keep tiers: %d/%d/%d", device, host, file);
        CHECK(has(said, "3 conversations on the card, 1 at most"), "resident line: %s", said.c_str());
        CHECK(has(said, "3 conversations in memory, 2 at most"), "keep line: %s", said.c_str());
    }

    // keep_bytes: parked (host) bytes past the byte limit - the byte limit, not the count, is named
    {
        const fs::path d = root / "keep_bytes";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        c.keep_bytes = 1;
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 2);
        for (conv::Record* r : rs) {
            std::string err;
            CHECK(st.park(*r, err), "park: %s", err.c_str());
        }
        const std::string said = capture_stderr(d, [&] { st.settle(); });
        st.wait_io();
        st.service(SIZE_MAX);
        int file = 0;
        for (conv::Record* r : st.records())
            if (r->tier == conv::Tier::file) ++file;
        CHECK(st.records().size() == 2 && file == 2, "keep_bytes saves both to the file: %zu records, %d files",
              st.records().size(), file);
        CHECK(has(said, "GB of conversations in RAM") && !has(said, "conversations in memory"), "keep_bytes line: %s", said.c_str());
    }

    // files: six saved, keep 1 - held settles to one device record, five files stand past four times keep
    {
        const fs::path d = root / "files";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 10, 1));
        make_records(st, 6);
        st.save_all();
        const std::string said = capture_stderr(d, [&] { st.settle(); });
        st.wait_io();
        st.service(SIZE_MAX);
        CHECK(st.records().size() == 5, "file limit drops one file: %zu", st.records().size());
        CHECK(has(said, "5 saved conversations, 4 at most"), "file line: %s", said.c_str());
    }

    // every conversation busy: nothing goes, and nothing is said
    {
        const fs::path d = root / "busy";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 1, 1));
        for (conv::Record* r : make_records(st, 3)) r->busy = true;
        CHECK(!has(capture_stderr(d, [&] { st.settle(); }), "at most"), "a busy conversation does not go");
    }

    fs::remove_all(root);
    std::printf("store_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
