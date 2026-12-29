#include "saguaro_qfn/platform/direct_file.hpp"
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
using strata::platform::DirectFile;
using strata::platform::Completion;
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
std::string g_temp_file;   // (the file atexit removes: a capturing lambda cannot become a void(*)())
// The run's temp file lives in the system's temp dir (TMPDIR), carries this run's pid, and is removed when the
// run ends any way but a signal (atexit; the catch's unlink covers the failed checks).  A run killed before that
// (kill -9, a power cut) leaves the file for the next run's sweep below: the same name prefix, the pid in it gone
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
    sweep_stale_temp_files("strata-direct-test-");
    const std::string tmpl = (std::filesystem::temp_directory_path() /
                              ("strata-direct-test-" + std::to_string((long) ::getpid()) + "-XXXXXX")).string();
    std::vector<char> name(tmpl.begin(), tmpl.end());
    name.push_back('\0');
    int fd = mkstemp(name.data());
    if (fd < 0) return 1;
    close(fd);
    const std::string file = name.data();
    g_temp_file = file;
    std::atexit([] { unlink(g_temp_file.c_str()); });
    void* memory = DirectFile::alloc_aligned(4096 * 18);
    try {
        check(memory != nullptr, "buffer allocation");
        { std::ofstream f(name.data(), std::ios::binary); std::string bytes(4096 * 16 + 17, 'x'); f.write(bytes.data(), bytes.size()); }
        DirectFile f;
        std::string error;
        setenv("SAGUARO_IO_THREADS", "4", 1);   // the pool's size (out-of-range values are clamped to 1..64)
        check(f.open(name.data(), error), error.c_str());
        check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");
        for (unsigned i = 0; i < 17; ++i)
            check(f.submit(i * 4096, static_cast<char*>(memory) + i * 4096, 4096, i, error), error.c_str());
        std::vector<bool> seen(17);
        unsigned count = 0;
        while (count < 17) {
            Completion c[17]; int n = f.wait(c, 17, 5000);
            check(n > 0, "completion timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated completion");
                seen[c[i].tag] = true; ++count;
                check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect full/EOF completion");
                check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "read data mismatch");
            }
        }
        std::jthread waker([&] { f.wake(); });
        Completion c; check(f.wait(&c, 1, 5000) == 1 && c.tag == DirectFile::WAKE_TAG, "wake lost");
        waker.join();
        check(f.submit(0, memory, 4096, 99, error), error.c_str());
        f.close(); // Must drain outstanding buffer writes before returning.
        std::memset(memory, 0, 4096);
        check(f.open(name.data(), error), error.c_str());
        check(f.wait(&c, 1, 0) == 0, "stale completion on reopen");
        check(f.submit(0, memory, 4096, 100, error), error.c_str());
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100, "reopened read failed");
        f.close();
        DirectFile::free_aligned(memory); unlink(file.c_str());
        std::cout << "direct_file_async: passed queued reads, short EOF, wake, close drain, reopen\n";
        return 0;
    } catch (const std::exception& e) {
        DirectFile::free_aligned(memory); unlink(file.c_str());
        std::cerr << e.what() << '\n'; return 1;
    }
}
