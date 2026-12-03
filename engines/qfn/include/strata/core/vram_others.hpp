// What the processes on one card hold (SAGUARO_VRAM_GIVEWAY's sampler).  No device API: AMD through the kernel's own
// counters (sysfs mem_info_vram_total / _used, the whole card, and DRM fdinfo drm-memory-vram per open DRM file), NVIDIA
// through NVML, dlopen'ed (never a link dependency: no NVML, no reading, and the engine falls back to cudaMemGetInfo).
// AMD needs sysfs: hipMemGetInfo counts what KFD (compute) allocated, not a game's or the desktop's graphics buffers.
// `root` prefixes /sys and /proc so a test can run it on a fake tree.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace strata::core::giveway {

struct ProcUse {
    int pid = 0;
    std::string name;
    int64_t bytes = 0;
};

struct Reading {
    bool ok = false;
    int64_t total_b = -1;
    int64_t used_b = -1;     ///< every process on the card
    int64_t others_b = -1;   ///< the other processes (-1: not known this round)
    int64_t self_b = -1;     ///< this process, as the driver counts it (-1: not known)
    std::vector<ProcUse> top;   ///< the other processes, largest first (at most 4)
    int64_t others_raw_b = -1;  ///< the per-process sum before bound_others (> others_b: it was clamped)
};

/// The invariant the per-process figures must keep: the others hold at most what the card has in use less this
/// process (sysfs / NVML's card figure is the truth; per-process counters double-count shared buffers on some
/// kernels).  Clamps others_b to it and scales `top` down by the same factor; true when it had to.
inline bool bound_others(Reading& r) {
    if (r.others_b < 0 || r.used_b < 0) return false;
    r.others_raw_b = r.others_b;
    const int64_t self = r.self_b >= 0 && r.self_b <= r.used_b ? r.self_b : 0;
    const int64_t cap = r.used_b - self;
    if (r.others_b <= cap) return false;
    const double f = r.others_b > 0 ? (double) cap / (double) r.others_b : 0.0;
    for (ProcUse& p : r.top) p.bytes = (int64_t) ((double) p.bytes * f);
    r.others_b = cap;
    return true;
}

/// "0000:03:00.0", lower case, a 4-digit domain - CUDA, HIP, NVML and sysfs spell the same bus id differently
/// ("00000000:03:00.0", upper case hex).  "" for something that is not a bus id.
inline std::string norm_pci(const std::string& id) {
    std::string s;
    for (char c : id) if (!std::isspace((unsigned char) c)) s += (char) std::tolower((unsigned char) c);
    const size_t a = s.find(':');
    if (a == std::string::npos || s.find(':', a + 1) == std::string::npos) return "";
    char* end = nullptr;
    const unsigned long dom = std::strtoul(s.substr(0, a).c_str(), &end, 16);
    if (a == 0 || end == nullptr || *end != '\0') return "";
    char buf[16];
    std::snprintf(buf, sizeof buf, "%04lx", dom);
    return std::string(buf) + s.substr(a);
}

/// One DRM fdinfo file (Documentation/gpu/drm-usage-stats.rst): its driver, device, client id and VRAM.
struct FdInfo {
    std::string driver;
    std::string pdev;
    uint64_t client_id = 0;
    bool has_client = false;
    int64_t vram_b = -1;     ///< what this client holds in VRAM of its own (resolved by parse_fdinfo)
    int64_t memory_b = -1, resident_b = -1, total_b = -1, shared_b = -1;   ///< the raw drm-*-vram fields
};

/// "123 KiB" / "4 MiB" / "5 GiB" / "77" (bytes) -> bytes; -1 when it is not a number.
inline int64_t parse_size(const char* v) {
    while (*v == ' ' || *v == '\t') ++v;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v) return -1;
    while (*end == ' ' || *end == '\t') ++end;
    int64_t mul = 1;
    if (std::strncmp(end, "KiB", 3) == 0) mul = int64_t(1) << 10;
    else if (std::strncmp(end, "MiB", 3) == 0) mul = int64_t(1) << 20;
    else if (std::strncmp(end, "GiB", 3) == 0) mul = int64_t(1) << 30;
    return (int64_t) n * mul;
}

/// False when the text names no DRM client (a plain file's fdinfo has only pos/flags/mnt_id).
inline bool parse_fdinfo(const std::string& text, FdInfo& out) {
    out = FdInfo();
    size_t at = 0;
    bool drm = false;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = line.substr(0, colon);
        const char* val = line.c_str() + colon + 1;
        while (*val == ' ' || *val == '\t') ++val;
        if (key == "drm-driver") {
            out.driver = val;
            drm = true;
        } else if (key == "drm-pdev") {
            out.pdev = norm_pci(val);
        } else if (key == "drm-client-id") {
            out.client_id = std::strtoull(val, nullptr, 10);
            out.has_client = true;
            drm = true;
        } else if (key == "drm-memory-vram") {   // (the legacy field: resident, shared buffers included)
            out.memory_b = parse_size(val);
        } else if (key == "drm-resident-vram") {
            out.resident_b = parse_size(val);
        } else if (key == "drm-total-vram") {
            out.total_b = parse_size(val);
        } else if (key == "drm-shared-vram") {   // (buffers shared with other clients - a compositor imports every
            out.shared_b = parse_size(val);       //  window's: counting them per client multiplies them)
        }
    }
    // resident VRAM, never the GTT / system regions, less what it shares with other clients (counted with none)
    out.vram_b = out.resident_b >= 0 ? out.resident_b : out.memory_b >= 0 ? out.memory_b : out.total_b;
    if (out.vram_b >= 0 && out.shared_b > 0) out.vram_b = std::max<int64_t>(0, out.vram_b - out.shared_b);
    return drm;
}

/// The other processes' share, from (pid, fdinfo) pairs: one DRM file can sit in several descriptors and processes
/// (dup, fork), so each client id counts once, for the lowest pid holding it (a game's parent before its children,
/// whatever order /proc lists them in).  Files of another card do not count.
struct FdSeen {
    int pid = 0;
    FdInfo info;
};
inline void sum_clients(std::vector<FdSeen> seen, const std::string& pci, int self_pid,
                        int64_t& self_b, int64_t& others_b, std::map<int, int64_t>& per_pid) {
    std::stable_sort(seen.begin(), seen.end(), [](const FdSeen& a, const FdSeen& b) { return a.pid < b.pid; });
    self_b = 0;
    others_b = 0;
    per_pid.clear();
    std::map<std::pair<std::string, uint64_t>, bool> counted;   // (client ids are per DRM device)
    for (const FdSeen& f : seen) {
        if (f.info.vram_b < 0 || !f.info.has_client) continue;
        if (f.info.pdev != pci) continue;   // (another card, or a file that does not say: an iGPU's must not count)
        const auto key = std::make_pair(f.info.pdev, f.info.client_id);
        if (counted.count(key)) continue;
        counted[key] = true;
        if (f.pid == self_pid) {
            self_b += f.info.vram_b;
        } else {
            others_b += f.info.vram_b;
            per_pid[f.pid] += f.info.vram_b;
        }
    }
}

inline std::vector<ProcUse> top_procs(const std::map<int, int64_t>& per_pid, size_t n) {
    std::vector<ProcUse> v;
    for (const auto& [pid, b] : per_pid) v.push_back({pid, std::string(), b});
    std::sort(v.begin(), v.end(), [](const ProcUse& a, const ProcUse& b) { return a.bytes > b.bytes; });
    if (v.size() > n) v.resize(n);
    return v;
}

/// A process name fit for a key=value line: no spaces, no '=' or ',' (a game's comm can hold anything).
inline std::string token_name(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '\n' || c == '\r') break;
        o += (std::isspace((unsigned char) c) || c == '=' || c == ',' || c == ':') ? '_' : c;
    }
    return o.empty() ? "?" : o.substr(0, 32);
}

class Sampler {
public:
    enum class Kind { None, Amd, Nvml };

    Sampler() = default;
    ~Sampler() { close(); }
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    /// Finds the card by its PCI bus id: AMD's sysfs node first, then NVML.  False (kind() None) when neither knows
    /// it; `why` says what was looked at.
    bool open(const std::string& pci_bus_id, int self_pid, std::string& why, const std::string& root = "") {
        close();
        pci_ = norm_pci(pci_bus_id);
        self_ = self_pid;
        root_ = root;
        if (pci_.empty()) {
            why = "no PCI bus id for the card";
            return false;
        }
#if defined(__linux__)
        dev_ = root_ + "/sys/bus/pci/devices/" + pci_;
        int64_t t = -1;
        if (read_int(dev_ + "/mem_info_vram_total", t) && t > 0) {
            kind_ = Kind::Amd;
            why = "amdgpu sysfs " + dev_ + " + DRM fdinfo";
            return true;
        }
        if (root_.empty() && open_nvml()) {
            kind_ = Kind::Nvml;
            why = "NVML (libnvidia-ml.so.1)";
            return true;
        }
        why = "neither " + dev_ + "/mem_info_vram_total nor NVML knows " + pci_;
#else
        why = "no sampler on this OS";
#endif
        return false;
    }

    void close() {
#if defined(__linux__)
        if (nvml_ != nullptr) {
            if (shutdown_) shutdown_();
            dlclose(nvml_);
        }
#endif
        nvml_ = nullptr;
        kind_ = Kind::None;
    }

    Kind kind() const { return kind_; }
    const char* kind_name() const { return kind_ == Kind::Amd ? "amdgpu" : kind_ == Kind::Nvml ? "nvml" : "none"; }

    /// Whether the card drives a display: 1 yes, 0 no, -1 not known.  AMD: any connector of its DRM card node
    /// "connected" in sysfs; NVIDIA: NVML's display mode / active.
    int drives_display() const {
#if defined(__linux__)
        if (kind_ == Kind::Amd) {
            DIR* d = opendir((dev_ + "/drm").c_str());
            if (d == nullptr) return -1;
            int any = 0;
            while (dirent* e = readdir(d)) {
                if (std::strncmp(e->d_name, "card", 4) != 0) continue;
                const std::string card = dev_ + "/drm/" + e->d_name;
                DIR* c = opendir(card.c_str());
                if (c == nullptr) continue;
                while (dirent* k = readdir(c)) {
                    std::string st;
                    if (std::strncmp(k->d_name, e->d_name, std::strlen(e->d_name)) == 0 && k->d_name[std::strlen(e->d_name)] == '-' &&
                        read_text(card + "/" + k->d_name + "/status", st, 32) && st.rfind("connected", 0) == 0)
                        any = 1;
                }
                closedir(c);
            }
            closedir(d);
            return any;
        }
        if (kind_ == Kind::Nvml) {
            int on = 0, mode = 0;
            const bool a = disp_active_ != nullptr && disp_active_(dev_h_, &on) == 0;
            const bool m = disp_mode_ != nullptr && disp_mode_(dev_h_, &mode) == 0;
            if (!a && !m) return -1;
            return (a && on) || (m && mode) ? 1 : 0;
        }
#endif
        return -1;
    }

    /// One reading.  `scan` also walks the processes (AMD: /proc/*/fd -> /dev/dri, then fdinfo; NVML: the running
    /// processes); without it `others_b` stays -1.  The whole-card figures are cheap (two small files, one call).
    Reading read(bool scan) {
        Reading r;
#if defined(__linux__)
        if (kind_ == Kind::Amd) {
            if (!read_int(dev_ + "/mem_info_vram_total", r.total_b) || !read_int(dev_ + "/mem_info_vram_used", r.used_b))
                return Reading();
            r.ok = true;
            if (scan) scan_amd(r);
            (void) bound_others(r);
        } else if (kind_ == Kind::Nvml) {
            struct Mem { unsigned long long total, free, used; } m{};
            if (mem_info_(dev_h_, &m) != 0) return Reading();
            r.total_b = (int64_t) m.total;
            r.used_b = (int64_t) m.used;
            r.ok = true;
            if (scan) scan_nvml(r);
            (void) bound_others(r);
        }
#else
        (void) scan;
#endif
        return r;
    }

private:
#if defined(__linux__)
    static bool read_text(const std::string& path, std::string& out, size_t cap = 8192) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) return false;
        out.resize(cap);
        const size_t n = std::fread(&out[0], 1, cap, f);
        std::fclose(f);
        out.resize(n);
        return true;
    }
    static bool read_int(const std::string& path, int64_t& v) {
        std::string t;
        if (!read_text(path, t, 64) || t.empty()) return false;
        char* end = nullptr;
        const long long x = std::strtoll(t.c_str(), &end, 10);
        if (end == t.c_str()) return false;
        v = x;
        return true;
    }
    std::string comm(int pid) const {
        std::string t;
        return read_text(root_ + "/proc/" + std::to_string(pid) + "/comm", t, 64) ? token_name(t) : std::string("?");
    }

    void scan_amd(Reading& r) {
        std::vector<FdSeen> seen;
        const std::string proc = root_ + "/proc";
        DIR* pd = opendir(proc.c_str());
        if (pd == nullptr) return;
        while (dirent* pe = readdir(pd)) {
            char* end = nullptr;
            const long pid = std::strtol(pe->d_name, &end, 10);
            if (end == pe->d_name || *end != '\0' || pid <= 0) continue;
            const std::string fd_dir = proc + "/" + pe->d_name + "/fd";
            DIR* fd = opendir(fd_dir.c_str());   // (another user's process: not readable, not counted)
            if (fd == nullptr) continue;
            while (dirent* fe = readdir(fd)) {
                if (fe->d_name[0] == '.') continue;
                char link[256];
                const ssize_t n = readlink((fd_dir + "/" + fe->d_name).c_str(), link, sizeof link - 1);
                if (n <= 0) continue;
                link[n] = '\0';
                if (std::strncmp(link, "/dev/dri/", 9) != 0) continue;
                std::string text;
                FdSeen s;
                s.pid = (int) pid;
                if (read_text(proc + "/" + pe->d_name + "/fdinfo/" + fe->d_name, text) && parse_fdinfo(text, s.info) &&
                    (s.info.driver.empty() || s.info.driver == "amdgpu"))
                    seen.push_back(std::move(s));
            }
            closedir(fd);
        }
        closedir(pd);
        std::map<int, int64_t> per;
        sum_clients(seen, pci_, self_, r.self_b, r.others_b, per);
        r.top = top_procs(per, 4);
        for (ProcUse& p : r.top) p.name = comm(p.pid);
    }

    // NVML through dlopen: the few calls, their C types spelled here (no nvml.h at build time)
    using Ret = int;
    struct ProcInfo { unsigned int pid; unsigned long long used; unsigned int gi, ci; };   // nvmlProcessInfo_v2_t
    bool open_nvml() {
        nvml_ = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (nvml_ == nullptr) return false;
        auto sym = [&](const char* n) { return dlsym(nvml_, n); };
        auto init = (Ret (*)()) sym("nvmlInit_v2");
        shutdown_ = (Ret (*)()) sym("nvmlShutdown");
        auto by_pci = (Ret (*)(const char*, void**)) sym("nvmlDeviceGetHandleByPciBusId_v2");
        mem_info_ = (Ret (*)(void*, void*)) sym("nvmlDeviceGetMemoryInfo");
        disp_active_ = (Ret (*)(void*, int*)) sym("nvmlDeviceGetDisplayActive");
        disp_mode_ = (Ret (*)(void*, int*)) sym("nvmlDeviceGetDisplayMode");
        compute_ = (Ret (*)(void*, unsigned int*, ProcInfo*)) sym("nvmlDeviceGetComputeRunningProcesses_v3");
        if (compute_ == nullptr) compute_ = (Ret (*)(void*, unsigned int*, ProcInfo*)) sym("nvmlDeviceGetComputeRunningProcesses_v2");
        graphics_ = (Ret (*)(void*, unsigned int*, ProcInfo*)) sym("nvmlDeviceGetGraphicsRunningProcesses_v3");
        if (graphics_ == nullptr) graphics_ = (Ret (*)(void*, unsigned int*, ProcInfo*)) sym("nvmlDeviceGetGraphicsRunningProcesses_v2");
        if (init == nullptr || by_pci == nullptr || mem_info_ == nullptr || init() != 0) {
            shutdown_ = nullptr;
            dlclose(nvml_);
            nvml_ = nullptr;
            return false;
        }
        if (by_pci(pci_.c_str(), &dev_h_) != 0) {
            close();
            return false;
        }
        return true;
    }
    void scan_nvml(Reading& r) {
        std::map<int, int64_t> per;
        int64_t self_b = 0;
        bool any = false;
        for (auto fn : {compute_, graphics_}) {
            if (fn == nullptr) continue;
            ProcInfo buf[64];
            unsigned int n = 64;
            if (fn(dev_h_, &n, buf) != 0) continue;
            any = true;
            for (unsigned int i = 0; i < n && i < 64; ++i) {
                // (NVML_VALUE_NOT_AVAILABLE, ~0ull: a process whose figure the driver will not say - WDDM, MIG)
                const int64_t b = buf[i].used == ~0ull ? 0 : (int64_t) buf[i].used;
                if ((int) buf[i].pid == self_) self_b = std::max(self_b, b);
                else per[(int) buf[i].pid] = std::max(per[(int) buf[i].pid], b);   // (a process listed twice: once)
            }
        }
        if (!any) return;
        r.self_b = self_b;
        r.others_b = 0;
        for (const auto& [pid, b] : per) r.others_b += b;
        r.top = top_procs(per, 4);
        for (ProcUse& p : r.top) p.name = comm(p.pid);
    }
#endif

    Kind kind_ = Kind::None;
    std::string pci_, root_, dev_;
    int self_ = 0;
    void* nvml_ = nullptr;
    void* dev_h_ = nullptr;
#if defined(__linux__)
    Ret (*shutdown_)() = nullptr;
    Ret (*mem_info_)(void*, void*) = nullptr;
    Ret (*disp_active_)(void*, int*) = nullptr;
    Ret (*disp_mode_)(void*, int*) = nullptr;
    Ret (*compute_)(void*, unsigned int*, ProcInfo*) = nullptr;
    Ret (*graphics_)(void*, unsigned int*, ProcInfo*) = nullptr;
#endif
};

}  // namespace strata::core::giveway
