// tests/pack_model_dir_test.cpp - a pack's weight files beside the pack when the pack's text header's model_dir is
// stale (include/saguaro/core/pack_model_dir.hpp, PLAN-ds4-pack-path-144 step 1): the named folder where it has the
// file (a file there is taken as it is - a short one stays the load's own to refuse), else the pack's parent
// folder's copy by name and size (a truncated copy is no shard).  Host code only, no GPU, no engine.
#include "saguaro/core/pack_model_dir.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

static int g_checks = 0, g_failures = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

// the folder's guard: every file it made goes with it, also when a check throws (ref/RULES.md 12-28)
struct Guard {
    fs::path dir;
    explicit Guard(const fs::path& d) : dir(d) {
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
    }
    ~Guard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// a file of `bytes` bytes (sparse: one byte at the end)
static void put(const fs::path& p, uint64_t bytes) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    if (bytes > 0) f.seekp((std::streamoff)(bytes - 1));
    if (bytes > 0) f.put(0);
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("pack_model_dir_test_" + std::to_string((long) ::getpid()));
    Guard g(root);

    // ---- the pack folder's parent
    CHECK(maya::core::pack_parent_folder("/a/b/c") == "/a/b");
    CHECK(maya::core::pack_parent_folder("a/b") == "a");
    CHECK(maya::core::pack_parent_folder("./maya-ds4") == ".");
    CHECK(maya::core::pack_parent_folder("/a/b/") == "/a");   // (a trailing slash: the pack's folder, not an empty one)
    CHECK(maya::core::pack_parent_folder("maya-ds4").empty());   // (a bare name: no parent to take)
    CHECK(maya::core::pack_parent_folder("/maya-ds4").empty());   // (one directly under the root: the same)

    // ---- the named folder has the file: taken as it is, whatever its size
    put(root / "named" / "shard.gguf", 10);
    std::string from;
    CHECK(maya::core::pack_weights_file((root / "named" / "maya-ds4").string(), (root / "named").string(),
                                        "shard.gguf", 100, &from) == (root / "named" / "shard.gguf").string());
    CHECK(from.empty());
    CHECK(maya::core::pack_weights_file((root / "named" / "maya-ds4").string(), (root / "named").string(),
                                        "shard.gguf", 0, &from) == (root / "named" / "shard.gguf").string());

    // ---- the named folder lacks it: the pack's parent's copy, by name and size
    put(root / "moved" / "shard.gguf", 4096);
    from.clear();
    CHECK(maya::core::pack_weights_file((root / "moved" / "maya-ds4").string(), (root / "gone").string(),
                                        "shard.gguf", 4096, &from) == (root / "moved" / "shard.gguf").string());
    CHECK(from == (root / "moved").string());
    CHECK(maya::core::pack_weights_file((root / "moved" / "maya-ds4").string(), (root / "gone").string(),
                                        "shard.gguf", 100, &from) == (root / "moved" / "shard.gguf").string());
    // a short copy is no shard: neither folder holds the file, and `from` stays unset
    from.clear();
    CHECK(maya::core::pack_weights_file((root / "moved" / "maya-ds4").string(), (root / "gone").string(),
                                        "shard.gguf", 4097, &from).empty());
    CHECK(from.empty());
    // neither folder has it at all
    CHECK(maya::core::pack_weights_file((root / "moved" / "maya-ds4").string(), (root / "gone").string(),
                                        "other.gguf", 0, &from).empty());
    CHECK(from.empty());
    // a file entry of a sub-folder: taken beside the pack the same way
    put(root / "moved" / "sub" / "vision.bin", 64);
    from.clear();
    CHECK(maya::core::pack_weights_file((root / "moved" / "maya-ds4").string(), (root / "gone").string(),
                                        "sub/vision.bin", 64, &from) == (root / "moved" / "sub" / "vision.bin").string());
    CHECK(from == (root / "moved").string());

    // ---- no model_dir named: the pack's parent's copy still stands in (need 0: an empty file is whole)
    put(root / "bare" / "empty.gguf", 0);
    from.clear();
    CHECK(maya::core::pack_weights_file((root / "bare" / "maya-ds4").string(), "", "empty.gguf", 0, &from) ==
          (root / "bare" / "empty.gguf").string());
    CHECK(from == (root / "bare").string());
    CHECK(maya::core::pack_weights_file((root / "bare" / "maya-ds4").string(), "", "no.gguf", 0, &from).empty());

    // ---- the pack's folder has no parent to take: a bare name, the named folder lacking the file
    from.clear();
    CHECK(maya::core::pack_weights_file("maya-ds4", (root / "gone").string(), "shard.gguf", 0, &from).empty());
    CHECK(from.empty());

    std::printf("pack_model_dir_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}