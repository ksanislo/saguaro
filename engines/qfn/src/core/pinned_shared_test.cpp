// Linux selftest for the optional MAP_SHARED backing of PinnedArena.
#include "saguaro_qfn/core/pinned.hpp"

#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <unistd.h>

std::string g_temp_file;   // (the file atexit removes: a capturing lambda cannot become a void(*)())
// The run's temp file lives in the system's temp dir (TMPDIR), carries this run's pid, and is removed when the
// run ends any way but a signal (atexit; the fail counter's paths all reach the run's own unlink).  A run killed
// before that leaves the file for the next run's sweep below: the same name prefix, the pid in it gone
// (kill(pid, 0)'s answer, as engines/qfn/metal's window.cpp asks).  A running twin's pid is alive: never another's.
void sweep_stale_temp_files(const std::string& prefix) {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(std::filesystem::temp_directory_path(), ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind(prefix, 0) != 0) continue;
        const std::string rest = name.substr(prefix.size());
        size_t i = 0;
        while (i < rest.size() && std::isdigit(static_cast<unsigned char>(rest[i]))) ++i;
        if (i == 0) continue;
        const long pid = std::strtol(rest.substr(0, i).c_str(), nullptr, 10);
        if (pid <= 0) continue;
        if (pid != (long) ::getpid() && (kill((pid_t) pid, 0) == 0 || errno == EPERM)) continue;
        std::filesystem::remove(e.path(), ec);
    }
}

int main() {
    sweep_stale_temp_files("strata-shared-arena-");
    const std::string tmpl = (std::filesystem::temp_directory_path() /
                              ("strata-shared-arena-" + std::to_string((long) ::getpid()) + "-XXXXXX")).string();
    std::vector<char> path_buf(tmpl.begin(), tmpl.end());
    path_buf.push_back('\0');
    const int fd = mkstemp(path_buf.data());
    if (fd < 0) {
        std::perror("mkstemp");
        return 2;
    }
    close(fd);
    const std::string path = path_buf.data();
    g_temp_file = path;
    std::atexit([] { unlink(g_temp_file.c_str()); });

    int fail = 0;
    const uint64_t bytes = 64u << 10;
    const uint64_t pack_hash = 0x0123456789abcdefull;
    const std::vector<uint64_t> no_bounds;
    {
        strata::core::PinnedArena first(bytes, no_bounds, 0, path, pack_hash);
        if (!first.valid()) {
            std::fprintf(stderr, "first shared arena failed: %s\n", first.note.c_str());
            fail = 1;
        } else {
            first.data()[123] = 0x5a;

            strata::core::PinnedArena second(bytes, no_bounds, 0, path, pack_hash);
            if (!second.valid()) {
                std::fprintf(stderr, "second shared arena failed: %s\n", second.note.c_str());
                fail = 1;
            } else if (second.data()[123] != 0x5a) {
                std::fprintf(stderr, "shared mapping did not expose the same bytes\n");
                fail = 1;
            }

            strata::core::PinnedArena wrong_pack(bytes, no_bounds, 0, path, pack_hash + 1);
            if (wrong_pack.valid() || wrong_pack.note.find("pack hash") == std::string::npos) {
                std::fprintf(stderr, "pack mismatch was not refused: %s\n", wrong_pack.note.c_str());
                fail = 1;
            }

            strata::core::PinnedArena wrong_size(bytes * 2, no_bounds, 0, path, pack_hash);
            if (wrong_size.valid() || wrong_size.note.find("expected") == std::string::npos) {
                std::fprintf(stderr, "size mismatch was not refused: %s\n", wrong_size.note.c_str());
                fail = 1;
            }
        }
    }

    if (unlink(path.c_str()) != 0) {
        std::perror("unlink");
        fail = 1;
    }
    std::printf("pinned_shared_test: %s\n", fail ? "FAILED" : "OK");
    return fail;
}
