#pragma once

// The RAM a runtime allocation (parking a conversation, saving or restoring a session file) may still take.
//
// Header-only since qfn-saves-145 step 1 (the src/core/conversation_memory.cpp TU left every build's inputs - the
// host's saves are runtime/conv's Store's, and the engine's own sources keep the sampler through this header until
// S10): the .cpp's bodies moved here verbatim, the file-scope anonymous-namespace atomic becoming one inline
// variable (detail::g_memory_limit_bytes - a header's anonymous-namespace variable would be one per TU, and the
// cap is set once at load and read from every thread), the helpers joining it in namespace detail.
//
// The RAM a runtime allocation (parking a conversation, saving or restoring a session file) may still take.
//
// available_host_bytes() is the smallest of
//   * MemAvailable (Windows: the available physical memory);
//   * the room under every memory limit of this process's cgroup and of each ancestor visible under
//     /sys/fs/cgroup (cgroup v2: memory.max and memory.high, each minus usage; cgroup v1:
//     memory.limit_in_bytes minus memory.usage_in_bytes);
//   * the operator's own cap, when one is set (--memory-limit-mib / SAGUARO_MEMORY_LIMIT_MIB): that many MiB minus
//     what the container uses now - the top visible cgroup's memory.current, or MemTotal - MemAvailable when the
//     cgroup files cannot be read.  For a container whose real limit sits on a parent cgroup it cannot see.
//
// Usage is memory.current as the kernel reports it, less one reclaimable kind: the clean inactive file cache of the
// same group (memory.stat inactive_file, v1 total_inactive_file, less dirty and writeback pages, never more than
// memory.current), which the kernel gives back at memory.high or the limit before it kills anything.  Nothing else is
// credited: active_file holds mlocked pages, and shmem is the pinned complements and the KV pool.  A memory.stat that
// is missing or unparsable gives no credit (it does not make the sample unknown).
// Pinned, locked and shared memory stays charged in full: a hard-limit kill is worse than a skipped park.
//
// Unknown telemetry is deliberately distinct from a measured zero.  A limit file that exists but cannot be parsed
// makes the sample unknown (fail closed); a file that is absent (no such controller, not mounted) is ignored.
// Not a reservation: other writers can take the room after the sample.

#include "platform/mac/mac_memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::core {

enum class MemorySource { meminfo, cgroup, flag };

const char* memory_source_name(MemorySource source);

/// One sample.  `available` is the smallest term; `source`, `limit` and `current` describe the term that was the
/// smallest (meminfo: MemTotal and MemTotal - MemAvailable; cgroup: that group's limit and memory.current; flag: the
/// operator's cap and the usage it was measured against).  `mem_available` is MemAvailable by itself (0 if unknown).
struct HostMemoryReading {
    uint64_t available = 0;
    MemorySource source = MemorySource::meminfo;
    uint64_t limit = 0;
    uint64_t current = 0;        ///< memory.current (meminfo: MemTotal - MemAvailable), before the credit
    uint64_t credit = 0;         ///< the clean inactive file cache counted as reclaimable (0 for meminfo)
    uint64_t mem_available = 0;
};

/// The files the sampler reads; the defaults are the real ones (tests point them at a fixture directory).
struct MemoryProbePaths {
    std::string meminfo = "/proc/meminfo";
    std::string self_cgroup = "/proc/self/cgroup";
    std::string cgroup_root = "/sys/fs/cgroup";
};

/// The operator's cap in bytes for the container/cgroup this engine runs in (0 = none).  Set once at start.
void set_memory_limit_bytes(uint64_t bytes);
uint64_t memory_limit_bytes();

/// Linux: reads `paths`.  `explicit_limit` 0 = no operator cap.  nullopt when the RAM cannot be determined.
std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit);

/// The real files (Windows: GlobalMemoryStatusEx) and the cap set by set_memory_limit_bytes().
std::optional<HostMemoryReading> sample_host_memory();

std::optional<uint64_t> available_host_bytes();

/// #3493: the conversation cache budget (MiB) --serve uses when --conversation-cache-mib was not given, from the RAM that is available
/// once the model is loaded: 40% of what is left above the parking floor, at most 8192 (four 100K-token agent conversations were
/// parked in 8 GiB in the report), in steps of 256, and 0 (off) when less than 1024 would be left to give.  Unknown telemetry: 0.
inline int64_t auto_conversation_cache_mib(std::optional<uint64_t> available, int64_t min_free_mib) {
    if (!available) return 0;
    const int64_t usable = (int64_t) (*available >> 20) - min_free_mib;
    if (usable <= 0) return 0;
    int64_t mib = usable * 2 / 5;
    if (mib > 8192) mib = 8192;
    mib -= mib % 256;
    return mib >= 1024 ? mib : 0;
}

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo);

/// SwapTotal - SwapFree from a /proc/meminfo-style stream (P124x: what the kernel has already parked to swap).
/// A stream without SwapTotal: unknown.  SwapTotal 0: no swap configured - 0 used.  Malformed lines: unknown.
std::optional<uint64_t> conversation_swap_used(std::istream& meminfo);

/// The same, read from /proc/meminfo now (nullopt off Linux or when the file cannot be read).
std::optional<uint64_t> host_swap_used_bytes();

/// pswpin + pswpout since boot, in bytes (PLAN-p125y c3): whether the swap is MOVING - a level above the bar
/// that only sits there is the memory of a past storm, not pressure (park_policy.hpp, swap_high).  Reads
/// /proc/vmstat on Linux; nullopt where the kernel has no such counters.
std::optional<uint64_t> host_swap_io_bytes();

inline bool conversation_memory_admit(std::optional<uint64_t> available,
                                      uint64_t allocation, uint64_t floor) {
    return available && *available >= floor && allocation <= *available - floor;
}

// ---- the sampler's bodies (the .cpp's, verbatim; qfn-saves-145 step 1) ---------------------------------------

namespace detail {

namespace fs = std::filesystem;

inline std::atomic<uint64_t> g_memory_limit_bytes{0};   // (one for the program: the .cpp's file-scope atomic, an inline variable here)

// "<key> <n> kB", exactly once, nothing else on the line; the value in bytes.  Anything else is unknown.
inline std::optional<uint64_t> meminfo_kb_bytes(std::istream& meminfo, const char* wanted) {
    std::optional<uint64_t> result;
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (!(fields >> key) || key != wanted) continue;
        if (result || !(fields >> value >> unit) || unit != "kB" || (fields >> extra)) return {};
        uint64_t kb = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kb);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            kb > std::numeric_limits<uint64_t>::max() / 1024) return {};
        result = kb * 1024;
    }
    if (meminfo.bad() || (meminfo.fail() && !meminfo.eof())) return {};
    return result;
}

// One cgroup control file: absent (no such file), a number, "max", or unusable (unreadable, empty, not a number).
struct Value {
    enum Kind { absent, bad, max, number } kind = absent;
    uint64_t n = 0;
};

inline Value read_value(const fs::path& path) {
    std::error_code ec;
    const bool there = fs::exists(path, ec);
    if (ec) return {Value::bad, 0};
    if (!there) return {};
    std::ifstream file(path);
    if (!file) return {Value::bad, 0};
    char buf[64];
    file.read(buf, sizeof buf);
    if (file.bad()) return {Value::bad, 0};
    size_t len = (size_t) file.gcount();
    if (len == sizeof buf) return {Value::bad, 0};
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ' || buf[len - 1] == '\t')) --len;
    if (len == 0) return {Value::bad, 0};
    if (len == 3 && std::string(buf, 3) == "max") return {Value::max, 0};
    Value v{Value::number, 0};
    const auto parsed = std::from_chars(buf, buf + len, v.n);
    if (parsed.ec != std::errc{} || parsed.ptr != buf + len) return {Value::bad, 0};
    return v;
}

// The one reclaimable kind that is credited: clean inactive file cache, from the same group's memory.stat
// (v2 inactive_file, v1 total_inactive_file), less its dirty and writeback pages when those are listed, and never
// more than the group's charged usage.  active_file (it holds mlocked pages) and shmem (pinned complements, the KV
// pool) are not credited.  A memory.stat that is missing or unparsable gives no credit - not an unknown sample.
inline uint64_t reclaimable_cache(const fs::path& dir, uint64_t current, bool v1) {
    std::ifstream stat(dir / "memory.stat");
    if (!stat) return 0;
    const char* inactive_key = v1 ? "total_inactive_file" : "inactive_file";
    const char* dirty_key = v1 ? "total_dirty" : "file_dirty";
    const char* writeback_key = v1 ? "total_writeback" : "file_writeback";
    std::optional<uint64_t> inactive;
    uint64_t dirty = 0, writeback = 0;
    std::string line;
    while (std::getline(stat, line)) {
        std::istringstream fields(line);
        std::string key, value, extra;
        if (!(fields >> key >> value) || (fields >> extra)) continue;
        uint64_t* target = key == dirty_key ? &dirty : key == writeback_key ? &writeback : nullptr;
        uint64_t n = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
        const bool ok = parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
        if (key == inactive_key) { if (!ok || inactive) return 0; inactive = n; }
        else if (target != nullptr) { if (!ok) return 0; *target = n; }
    }
    if (!inactive) return 0;
    uint64_t credit = std::min(*inactive, current);
    credit = dirty >= credit ? 0 : credit - dirty;
    credit = writeback >= credit ? 0 : credit - writeback;
    return credit;
}

// What the cgroup files say: every finite limit with the usage charged against it (and the cache credit of that
// group), and the usage and credit of the topmost visible group (the root of this namespace - what a container's own
// limit is measured over).
struct CgroupScan {
    struct Limit { uint64_t limit, current, credit; };
    std::vector<Limit> limits;
    std::optional<uint64_t> root_current;
    uint64_t root_credit = 0;
    bool any_files = false;
};

// `dirs` runs from the top visible group down to the process's own.  False when a file that is there cannot be used.
inline bool scan_levels(const std::vector<fs::path>& dirs, const char* const* limit_names, size_t n_limits,
                        const char* current_name, bool v1, CgroupScan& out) {
    for (size_t i = 0; i < dirs.size(); ++i) {
        const Value current = read_value(dirs[i] / current_name);
        std::vector<Value> limits;
        for (size_t k = 0; k < n_limits; ++k) limits.push_back(read_value(dirs[i] / limit_names[k]));
        bool unusable = current.kind == Value::bad || current.kind == Value::max;
        bool finite_limit = false;
        for (const Value& v : limits) {
            unusable = unusable || v.kind == Value::bad;
            finite_limit = finite_limit || v.kind == Value::number;
        }
        if (unusable) return false;
        if (current.kind == Value::absent) {
            if (finite_limit) return false;   // a limit with no usage beside it: the room cannot be told
            continue;                          // no memory controller at this level (e.g. the host's root group)
        }
        out.any_files = true;
        const uint64_t credit = reclaimable_cache(dirs[i], current.n, v1);
        if (i == 0) { out.root_current = current.n; out.root_credit = credit; }
        for (const Value& v : limits) {
            if (v.kind != Value::number) continue;
            if (v1 && v.n >= (1ull << 62)) continue;   // v1's "unlimited" is a number near 2^63
            out.limits.push_back({v.n, current.n, credit});
        }
    }
    return true;
}

// "/a/b/c" -> root, root/a, root/a/b, root/a/b/c, cut at the first one that is not a directory here: a container
// without its own cgroup namespace sees its group's host path in /proc/self/cgroup, but only its own subtree under
// the mount, so the deepest one that exists (at worst the mount itself) is the nearest group we can read.
inline bool group_dirs(const fs::path& root, const std::string& group, std::vector<fs::path>& dirs) {
    dirs.clear();
    std::vector<std::string> names;
    std::istringstream parts(group);
    for (std::string part; std::getline(parts, part, '/');) {
        if (part.empty()) continue;
        if (part == "." || part == "..") return false;   // never walk out of the mount, nor trust a path that tries
        names.push_back(part);
    }
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return true;   // nothing mounted: no cgroup terms
    dirs.push_back(root);
    fs::path at = root;
    for (const std::string& part : names) {
        at /= part;
        if (!fs::is_directory(at, ec)) break;
        dirs.push_back(at);
    }
    return true;
}

inline bool scan_cgroups(const MemoryProbePaths& paths, CgroupScan& out) {
    std::optional<std::string> v2_group, v1_group;
    std::ifstream groups(paths.self_cgroup);
    if (!groups) {
        v2_group = "/";   // no /proc/self/cgroup: the mount's own top group is still readable
    } else {
        std::string line;
        while (std::getline(groups, line)) {
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            const std::string controllers = line.substr(c1 + 1, c2 - c1 - 1), group = line.substr(c2 + 1);
            if (line.compare(0, c1, "0") == 0 && controllers.empty()) { v2_group = group; continue; }
            std::istringstream names(controllers);
            for (std::string name; std::getline(names, name, ',');)
                if (name == "memory") v1_group = group;
        }
    }
    std::vector<fs::path> dirs;
    if (v2_group) {
        if (!group_dirs(paths.cgroup_root, *v2_group, dirs)) return false;
        static const char* const names[] = {"memory.max", "memory.high"};
        if (!scan_levels(dirs, names, 2, "memory.current", false, out)) return false;
    }
    if (!out.any_files && v1_group) {   // cgroup v1: the memory controller's own tree
        if (!group_dirs(fs::path(paths.cgroup_root) / "memory", *v1_group, dirs)) return false;
        static const char* const names[] = {"memory.limit_in_bytes"};
        if (!scan_levels(dirs, names, 1, "memory.usage_in_bytes", true, out)) return false;
    }
    return true;
}

inline std::optional<HostMemoryReading> combine(std::optional<uint64_t> available, std::optional<uint64_t> total,
                                                 const CgroupScan& cg, uint64_t explicit_limit) {
    if (!available) return {};
    HostMemoryReading r;
    r.mem_available = *available;
    r.available = *available;
    r.source = MemorySource::meminfo;
    r.limit = total.value_or(0);
    r.current = total && *total >= *available ? *total - *available : 0;
    for (const CgroupScan::Limit& l : cg.limits) {
        const uint64_t used = l.current - l.credit;   // credit <= current
        const uint64_t room = l.limit > used ? l.limit - used : 0;
        if (room < r.available) {
            r.available = room;
            r.source = MemorySource::cgroup;
            r.limit = l.limit;
            r.current = l.current;
            r.credit = l.credit;
        }
    }
    if (explicit_limit != 0) {
        uint64_t used = 0, credit = 0;
        if (cg.root_current) { used = *cg.root_current; credit = cg.root_credit; }
        else if (total && *total >= *available) used = *total - *available;
        else return {};
        const uint64_t net = used - credit;
        const uint64_t room = explicit_limit > net ? explicit_limit - net : 0;
        if (room <= r.available) {   // a tie goes to the operator's number: it is the one that names the real cap
            r.available = room;
            r.source = MemorySource::flag;
            r.limit = explicit_limit;
            r.current = used;
            r.credit = credit;
        }
    }
    return r;
}

} // namespace detail

inline const char* memory_source_name(MemorySource source) {
    switch (source) {
    case MemorySource::flag: return "flag";
    case MemorySource::cgroup: return "cgroup";
    default: return "meminfo";
    }
}

inline std::optional<uint64_t> conversation_mem_available(std::istream& meminfo) {
    return detail::meminfo_kb_bytes(meminfo, "MemAvailable:");
}

inline std::optional<uint64_t> conversation_swap_used(std::istream& meminfo) {
    std::optional<uint64_t> total, free;
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (!(fields >> key) || (key != "SwapTotal:" && key != "SwapFree:")) continue;
        std::optional<uint64_t>& into = key == "SwapTotal:" ? total : free;
        if (into || !(fields >> value >> unit) || unit != "kB" || (fields >> extra)) return {};
        uint64_t kb = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kb);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            kb > std::numeric_limits<uint64_t>::max() / 1024)
            return {};
        into = kb * 1024;
    }
    if (meminfo.bad() || (meminfo.fail() && !meminfo.eof())) return {};
    if (!total) return {};                    // no SwapTotal line: the kernel's swap picture is unknown
    if (!free) return {};                     // SwapTotal without SwapFree: do not guess
    return *total >= *free ? *total - *free : 0;
}

inline std::optional<uint64_t> host_swap_used_bytes() {
#if defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo) return {};
    return conversation_swap_used(meminfo);
#elif defined(__APPLE__)
    // macOS keeps its swap files long after the pressure that filled them has passed, so the swap in use says
    // nothing about now on its own: it counts only while the kernel says memory is under pressure (warning or
    // critical), 0 at the normal level - the same "the host is out of RAM now" the Linux reading stands for
    uint64_t used = 0;
    if (!saguaro::mem::mac_swap_used(used)) return {};
    return saguaro::mem::mac_memory_pressure() >= 2 ? used : 0;
#else
    return {};
#endif
}

inline std::optional<uint64_t> host_swap_io_bytes() {
#if defined(__linux__)
    // PLAN-p125y c3: pswpin + pswpout (pages since boot) - the swap's MOVEMENT, which the meminfo level hides.
    // macOS gates its swap reading on its memory-pressure level (above), which already says NOW; Windows has
    // no swap-in/out counter: off those the caller keeps the level-only rule (park::Memory::swap_recent unset).
    std::ifstream vmstat("/proc/vmstat");
    if (!vmstat) return {};
    uint64_t pages = 0;
    bool found = false;
    std::string line;
    while (std::getline(vmstat, line)) {
        std::istringstream fields(line);
        std::string key, value;
        if (!(fields >> key >> value) || (key != "pswpin" && key != "pswpout")) continue;
        uint64_t n = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) return {};
        pages += n;
        found = true;
    }
    if (!found) return {};   // a kernel that does not export the counters: unknown, not zero
    const long ps = sysconf(_SC_PAGESIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096;
    if (pages > std::numeric_limits<uint64_t>::max() / page) return {};
    return pages * page;
#else
    return {};
#endif
}

inline void set_memory_limit_bytes(uint64_t bytes) { detail::g_memory_limit_bytes.store(bytes, std::memory_order_relaxed); }
inline uint64_t memory_limit_bytes() { return detail::g_memory_limit_bytes.load(std::memory_order_relaxed); }

inline std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit) {
    std::ifstream avail_file(paths.meminfo);
    if (!avail_file) return {};
    const std::optional<uint64_t> available = conversation_mem_available(avail_file);
    if (!available) return {};
    std::ifstream total_file(paths.meminfo);
    std::optional<uint64_t> total;
    if (total_file) total = detail::meminfo_kb_bytes(total_file, "MemTotal:");
    detail::CgroupScan cg;
    if (!detail::scan_cgroups(paths, cg)) {
        // Without an operator cap the cgroup files are only an extra: the guard falls back to MemAvailable alone (what
        // 0.1.41 used), once-warned.  With a cap the usage cannot be told, so the sample stays unknown.
        if (explicit_limit != 0) return {};
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "[strata] memory guard: the cgroup memory files could not be read or parsed, using "
                                 "MemAvailable; set --memory-limit-mib to the container's limit\n");
        cg = detail::CgroupScan{};
    }
    return detail::combine(available, total, cg, explicit_limit);
}

inline std::optional<HostMemoryReading> sample_host_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    // #1607: the commit limit (RAM + page file) refuses an allocation while physical RAM is still free
    if (!GlobalMemoryStatusEx(&status)) return {};
    return detail::combine(std::min<uint64_t>(status.ullAvailPhys, status.ullAvailPageFile), status.ullTotalPhys, detail::CgroupScan{}, memory_limit_bytes());
#elif defined(__linux__)
    return sample_host_memory(MemoryProbePaths{}, memory_limit_bytes());
#elif defined(__APPLE__)
    // free + speculative + inactive + purgeable pages (MemAvailable's sense), of hw.memsize; no cgroups on macOS
    saguaro::mem::MacHostMemory m;
    if (!saguaro::mem::mac_host_memory(m)) return {};
    return detail::combine(m.available, m.total, detail::CgroupScan{}, memory_limit_bytes());
#else
    return {};
#endif
}

inline std::optional<uint64_t> available_host_bytes() {
    const auto reading = sample_host_memory();
    if (!reading) return {};
    return reading->available;
}

} // namespace strata::core
