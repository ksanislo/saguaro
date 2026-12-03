// src/ling/ling_lane_graphs.hpp - Ling decode layer graphs (SAGUARO_LING_DECODE_GRAPH, ling_model.cu): the device
// side of a decode layer - norm, attention, router, resolver, resident-expert rows, shared expert, and the two
// pinned D2H route copies - captured once per shape and replayed token after token, where a whole-step graph is
// impossible because the CPU-lane MoE path answers its experts between layers (a host event wait splits the step).
// One graph a layer per shape; the host tail (the lane's expert rows, the promo bookkeeping, the residual add)
// launches direct around it, exactly as it does today.
//
// What a capture bakes: kernel arguments. Everything that moves per token - the token, the position, the cache
// length (d_step), the expert slots (fl.slot / eptr / who), the rope level (d_rope) - is read from device memory
// by the captured launches, never passed as an argument. What may not move under a live graph: the layer's shapes
// and weight pointers, l.n_res / fl (the resolver takes FetchLayer by value - the pool's give-way path,
// Model::graphs_off, destroys every graph with it), k_gpu and the branch the layer takes (they select the key),
// and every buffer's address (all allocated at the load; the elastic pool moves granules, never the VA).
//
// A body must ONLY launch device work (kernels, memcpys, event records/waits on the GPU's own streams) - no host
// waits, no host branches that read device results. Streams it forks from the capture stream (the s_d2h copies)
// rejoin it through the events the body records, so the capture is well formed. A failed capture enqueues nothing
// on the device and sets capture_failed; the caller runs the body direct instead, for this engine's life.
#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <map>
#include <string>

namespace ling::fast {

struct LaneKey {
    int il = 0;      // the layer this graph holds (dense-lead and MoE layers differ; bodies are per layer)
    int k_gpu = 0;   // misses fetched on the GPU this layer (baked into the resolver's arguments)
    int lane = 0;    // 1: the CPU-lane branch (route pack + tail); 0: the GPU-fetch / full-resident branch
    int norm = 0;    // 1: the body carries the layer's own rmsnorm (a fused next_norm from the layer before left 0)

    bool operator<(const LaneKey& b) const {
        if (il != b.il) return il < b.il;
        if (lane != b.lane) return lane < b.lane;
        if (k_gpu != b.k_gpu) return k_gpu < b.k_gpu;
        return norm < b.norm;
    }
    bool operator==(const LaneKey& b) const {
        return il == b.il && lane == b.lane && k_gpu == b.k_gpu && norm == b.norm;
    }
};

class LaneGraphs {
public:
    /// Replay the graph this key had, or capture `body` once, instantiate, and launch what was captured.
    /// `replayed` says whether the body was skipped (the graph already existed). A capture that fails - the
    /// begin, the body, the end or the instantiate - leaves nothing of it on the device, sets capture_failed
    /// (the caller then decodes with direct launches) and reports the reason in `err`.
    bool enqueue(const LaneKey& key, cudaStream_t stream, const std::function<bool()>& body, bool& replayed,
                 std::string& err) {
        replayed = false;
        const auto it = execs_.find(key);
        if (it != execs_.end()) {
            const cudaError_t le = cudaGraphLaunch(it->second, stream);
            if (le != cudaSuccess) {
                err = std::string("ling decode graph: replay failed: ") + cudaGetErrorString(le);
                return false;
            }
            ++replays;
            return true;
        }
        const cudaError_t be = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (be != cudaSuccess) {
            (void) cudaGetLastError();
            capture_failed = true;
            err = std::string("ling decode graph: capture refused: ") + cudaGetErrorString(be);
            return false;
        }
        bool ok = false;
        try {
            ok = body();
        } catch (...) {
            ok = false;   // (a CK failure inside the body: end the capture before anything else touches the stream)
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ee = cudaStreamEndCapture(stream, &graph);
        const cudaError_t le = cudaGetLastError();
        if (!ok || ee != cudaSuccess || le != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            capture_failed = true;
            err = ok ? std::string("ling decode graph: capture failed: ") + cudaGetErrorString(ee != cudaSuccess ? ee : le)
                     : std::string("ling decode graph: the captured body failed");
            return false;
        }
        size_t nodes = 0;
        cudaGraphGetNodes(graph, nullptr, &nodes);
        if (nodes == 0) {   // (an empty graph: the body launched nothing - the registry's own rule that a zero-node
            cudaGraphDestroy(graph);   //  capture is a wiring mistake, not something to replay forever)
            capture_failed = true;
            err = "ling decode graph: the captured body launched nothing";
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess) {
            (void) cudaGetLastError();
            capture_failed = true;
            err = std::string("ling decode graph: instantiate failed: ") + cudaGetErrorString(ie);
            return false;
        }
        execs_.emplace(key, exec);
        const cudaError_t ge = cudaGraphLaunch(exec, stream);
        if (ge != cudaSuccess) {
            err = std::string("ling decode graph: first replay failed: ") + cudaGetErrorString(ge);
            return false;
        }
        ++captures;
        return true;
    }

    /// Destroy every graph (a pool give-way rebuilt the slot tables the bodies baked - Model::graphs_off).
    void clear() {
        for (auto& kv : execs_) cudaGraphExecDestroy(kv.second);
        execs_.clear();
    }

    size_t size() const { return execs_.size(); }
    unsigned long long captures = 0, replays = 0;
    bool capture_failed = false;   // set by a failed enqueue; the caller breaks over to direct launches

private:
    std::map<LaneKey, cudaGraphExec_t> execs_;
    uint64_t pending_launches_ = 0;
};

}  // namespace ling::fast
