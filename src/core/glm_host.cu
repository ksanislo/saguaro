// src/core/glm_host.cu - the engine under the shared model host (models/glm): the conversations' state is memory the
// host allocated, handed in for one call.
//
// Every state pointer of a part is `state_` plus an offset (glm_multi.cu's seq_bind swaps the same members), so a call
// binds a conversation by pointing them at the host's regions: the fixed part (seq_layout's arena without the latent
// rows) is `state_`, the latent rows and the pooled indexer keys are regions of their own, reached by the distance from
// it - as the elastic layout reaches its caches inside one reservation, pool_x_ null.
#include "glm_draft_batch.hpp"
#include "glm_rows_state.hpp"
#include "saguaro/core/glm_kv_window.hpp"
#include "saguaro/platform/env_switch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <span>
#include <vector>

namespace maya::core {

namespace {
// the fixed part's last bytes: which position the recurrent states stand at
struct HostMark {
    uint64_t magic = 0;
    int64_t pos = -1;
    int64_t win = -1;   // (a verify window ran over the states and was never committed: its first position.  The
                        // states stand past pos until rolled back through the window's record - host_win_rollback.
                        // -1: no window under way.  Read with glm_draft_batch.hpp's win_step.)
};
constexpr uint64_t kHostMagic = 0x31484d4c47ull;   // "GLMH1"

// SAGUARO_GLM_HOST_DRAFT_BATCH (off by default, ref/RULES.md): one host_draft_run call drafts every request of the
// step, the ones that can together in groups of hd_slots_ rows (glm_draft_batch.hpp's plan, host_draft_batch_run).
// Off - the default - the chain is host_draft_run's own, one row a step, and nothing below it runs.  (Read through
// getenv so tools/check_env_ban.py sees the read and config/env_reads_allow.txt carries it: the lint's two C++
// shapes are saguaro_env("X") and getenv("SAGUARO_X"), and maya::platform::env_switch is neither.)
bool host_draft_batch_on() {
    static const bool on = maya::platform::env_switch_value(std::getenv("SAGUARO_GLM_HOST_DRAFT_BATCH"));
    return on;
}

int64_t floats_from(const float* base, const void* p) {
    return ((int64_t) (intptr_t) p - (int64_t) (intptr_t) base) / (int64_t) sizeof(float);
}
bool stands_at(const HostMark& m, int64_t pos, std::string& err) {   // (the KDA states serve the one position they stand at)
    if (m.magic == kHostMagic && m.pos == pos) return true;
    err = "the conversation's recurrent state stands at " +
          (m.magic == kHostMagic ? std::to_string(m.pos) : std::string("no position")) + ", not at " + std::to_string(pos);
    return false;
}
}  // namespace

Glm5Model::HostPart Glm5Model::host_part() const {
    HostPart h;
    h.dev = dev_;
    h.l0 = l0_;
    h.l1 = l1_;
    int64_t floats = (int64_t) 2 * g_.hc * g_.n_embd;
    int n_kda = 0;
    for (int il = l0_; il < l1_; ++il) {
        if (g_.is_recr(il)) {
            floats += (int64_t) g_.d_inner() * g_.kda_head_dim + (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
            ++n_kda;
        } else {
            floats += (int64_t) 2 * g_.idx_key * ik_ring_;
            ++h.runs;
        }
    }
    // the verify window's record (host_drafts() on): each recurrent layer's states before the window and its window
    // rows' KDA inputs; the part holding the NextN block also the block's two indexer rings and the window rows'
    // trunk hidden states.  All of it stands between the layers and the position mark (host_win_record's layout).
    const int W = host_draft_width();
    if (host_drafts_ > 0 && n_kda > 0) {
        const int64_t DI = g_.d_inner();
        const int64_t run = DI * g_.kda_head_dim + 3 * DI * (g_.d_conv - 1);
        const int64_t kin = (int64_t) W * (3 * DI + 2 * g_.kda_head_dim + g_.n_head);
        h.rec_bytes = (uint64_t) n_kda * (run + kin) * sizeof(float);
        floats += (int64_t) n_kda * (run + kin);
    }
    if (host_drafts_ > 0 && mtp_il_ >= 0) {
        h.mtp_ring_bytes = (uint64_t) 2 * g_.idx_key * ik_ring_ * sizeof(float);
        h.hx_bytes = (uint64_t) W * g_.n_embd * sizeof(float);
        floats += (int64_t) 2 * g_.idx_key * ik_ring_ + (int64_t) W * g_.n_embd;
    }
    h.fixed_bytes = (uint64_t) floats * sizeof(float) + kHostMarkBytes;
    h.lat_row = lat_q8_ ? (uint64_t) maya::kernels::glmf::lat8_rec_bytes(g_.kv_lora) : (uint64_t) g_.kv_lora * 2;
    h.pool_row = (uint64_t) g_.idx_key * sizeof(float) / (uint64_t) g_.idx_kpool;
    return h;
}

std::vector<Glm5Model::HostPart> Glm5Model::host_parts() const {
    std::vector<HostPart> r;
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) r.push_back(m->host_part());
    return r;
}

// One conversation's regions on one part, as the engine's offsets from its fixed part.
struct Glm5Model::HostConv {
    float* state = nullptr;
    int64_t pos = 0, cells = 0;
    std::vector<int64_t> kda_S, kda_conv, dsa_lat, dsa_ik, dsa_ig, dsa_pool;
    // the K/V window (unit 5): per DSA layer the host-tier latent run's base (absolute position; null with no
    // window).  dsa_lat is offset by -split so a position p >= split lands at p - split in the card's window.
    std::vector<uint16_t*> dsa_lat_host;
    int64_t split = 0;
    std::array<const void*, 6> caches{};   // what a captured graph depends on beside `state` (the window's shape too)
    // the verify window's record on this part (host_drafts() on): the recurrent states before the window (rec_bak,
    // one `run_floats` run per recurrent layer, in kin_of order) and the window rows' KDA inputs (rec_kin, one
    // `kin_layer` run per recurrent layer); on the part holding the NextN block, its two indexer rings (mtp_ik /
    // mtp_ig) and the window rows' trunk hidden states (hx, W x n_embd).  null with host_drafts() off.
    float *rec_bak = nullptr, *rec_kin = nullptr, *mtp_ik = nullptr, *mtp_ig = nullptr, *hx = nullptr;
    int64_t run_floats = 0, kin_layer = 0;
    int n_kda = 0;
};

// A step under way: its rows on every part, each part's pinned buffers and its last event.
struct Glm5Model::HostLane {
    struct Part {
        std::vector<HostConv> row;
        HostMark *was = nullptr, *now = nullptr;   // pinned, one a row: the mark found, the mark left
        float *emb_h = nullptr, *hop_h = nullptr;  // pinned, one a row
        std::vector<cudaEvent_t> ev_hop;
        cudaEvent_t done = nullptr;
        bool sent = false;
    };
    std::vector<Part> part;
    int cap = 0, n = 0;
    bool busy = false, settled = false;   // begun and not finished; its events waited for already
    std::string failed;
};

bool Glm5Model::host_open(const HostState& s, int64_t pos, HostConv& c, std::string& err) {
    const HostPart h = host_part();
    if (s.fixed == nullptr || s.fixed_bytes < h.fixed_bytes ||
        (h.runs > 0 && (s.lat == nullptr || s.pool == nullptr || s.cells <= 0 || s.cells % g_.idx_kpool != 0))) {
        err = "glm host: CUDA" + std::to_string(dev_) + ": the conversation's regions do not fit the layout (fixed " +
              std::to_string(s.fixed_bytes) + " of " + std::to_string(h.fixed_bytes) + " bytes, " +
              std::to_string(s.cells) + " cells)";
        return false;
    }
    // the K/V window (unit 5): [0, split) in the host's pinned region, [split, split + lat_cells) in the card's -
    // together they must cover the conversation's positions, within the indexer's whole-context cells.  The bounds
    // are window_why's (glm_kv_window.hpp - the one description row_regions and the test hold to too)
    if (s.split > 0) {
        WindowView w;
        w.vram = s.lat;
        w.vram_cells = s.lat_cells;
        w.host = s.lat_host;
        w.host_cells = s.host_cells;
        w.split = s.split;
        w.indexer_cells = s.cells;
        w.both = true;   // (a split above 0 is the windowed part's, declared Tier::both at the load)
        if (const std::string why = window_why(w, "glm host: CUDA" + std::to_string(dev_) + ": "); !why.empty()) {
            err = why;
            return false;
        }
    }
    if (host_drafts_ > 0 && mtp_il_ >= 0 && s.drafter == nullptr) {
        err = "glm host: CUDA" + std::to_string(dev_) + ": the conversation carries no drafter part, the NextN block's";
        return false;
    }
    c.state = (float*) s.fixed;
    c.pos = pos;
    c.split = s.split;
    c.cells = h.runs > 0 ? (s.split > 0 ? s.split + s.lat_cells : s.cells) : max_ctx_;
    c.caches = {s.lat, s.pool, s.lat_host, (const void*) (intptr_t) s.split, (const void*) (intptr_t) s.lat_cells,
                (const void*) (intptr_t) s.cells};
    c.kda_S = kda_S_;   // (the sizes)
    c.kda_conv = kda_conv_;
    c.dsa_lat = dsa_lat_;
    c.dsa_ik = dsa_ik_;
    c.dsa_ig = dsa_ig_;
    c.dsa_pool = dsa_pool_;
    c.dsa_lat_host.resize((size_t) g_.n_layers + 1);   // (the NextN block's index too - null: its rows are not windowed)
    int64_t at = (int64_t) 2 * g_.hc * g_.n_embd;
    int64_t run = 0;
    for (int il = l0_; il < l1_; ++il) {
        if (g_.is_recr(il)) {
            c.kda_S[(size_t) il] = at;
            at += (int64_t) g_.d_inner() * g_.kda_head_dim;
            c.kda_conv[(size_t) il] = at;
            at += (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
            ++c.n_kda;
        } else {
            c.dsa_ik[(size_t) il] = at;
            at += (int64_t) g_.idx_key * ik_ring_;
            c.dsa_ig[(size_t) il] = at;
            at += (int64_t) g_.idx_key * ik_ring_;
            // the card's run, offset by -split so a position p >= split lands at p - split; with no window
            // (split 0, lat_cells == cells) this is the offset before the window.  window_card_run /
            // window_host_run (glm_kv_window.hpp - the one description the test re-derives too)
            c.dsa_lat[(size_t) il] = floats_from(
                c.state, (const char*) s.lat + window_card_run(run, s.lat_cells, (int64_t) h.lat_row, s.split));
            c.dsa_lat_host[(size_t) il] =
                s.split > 0
                    ? (uint16_t*) ((const char*) s.lat_host + window_host_run(run, s.host_cells, (int64_t) h.lat_row))
                    : nullptr;
            c.dsa_pool[(size_t) il] = floats_from(c.state, (const char*) s.pool + run * s.cells * (int64_t) h.pool_row);
            ++run;
        }
    }
    // the window's record + the NextN block's own caches (host_drafts() on)
    if (host_drafts_ > 0) {
        const int64_t DI = g_.d_inner();
        c.run_floats = DI * g_.kda_head_dim + 3 * DI * (g_.d_conv - 1);
        c.kin_layer = (int64_t) host_draft_width() * (3 * DI + 2 * g_.kda_head_dim + g_.n_head);
        if (c.n_kda > 0) {
            c.rec_bak = c.state + at;
            c.rec_kin = c.rec_bak + (int64_t) c.n_kda * c.run_floats;
            at += (int64_t) c.n_kda * (c.run_floats + c.kin_layer);
        }
        if (mtp_il_ >= 0) {
            c.mtp_ik = c.state + at;
            c.mtp_ig = c.mtp_ik + (int64_t) g_.idx_key * ik_ring_;
            at += (int64_t) 2 * g_.idx_key * ik_ring_;
            c.hx = c.state + at;
            at += (int64_t) host_draft_width() * g_.n_embd;
            // the block's DSA caches: its latent rows in the drafter part, its pooled keys in the indexer part's
            // run past the trunk's, its two rings in the fixed part above
            c.dsa_lat[(size_t) mtp_il_] = floats_from(c.state, s.drafter);
            c.dsa_pool[(size_t) mtp_il_] = floats_from(c.state, (const char*) s.pool + run * s.cells * (int64_t) h.pool_row);
            c.dsa_ik[(size_t) mtp_il_] = floats_from(c.state, c.mtp_ik);
            c.dsa_ig[(size_t) mtp_il_] = floats_from(c.state, c.mtp_ig);
        }
    }
    return true;
}

void Glm5Model::host_use(const HostConv& c) {
    state_ = c.state;
    state_bytes_ = host_part().fixed_bytes;
    pos_ = c.pos;
    kda_S_ = c.kda_S;
    kda_conv_ = c.kda_conv;
    dsa_lat_ = c.dsa_lat;
    dsa_ik_ = c.dsa_ik;
    dsa_ig_ = c.dsa_ig;
    dsa_pool_ = c.dsa_pool;
    dsa_lat_host_ = c.dsa_lat_host;   // the K/V window's host-tier runs (null with no window)
    host_split_ = c.split;
    host_cells_ = c.cells;
    mtp_hx_pos_ = -1;
    // a captured layer graph holds the caches' addresses and is found again by the residual's alone (LayerGraphs::Key):
    // a conversation whose caches moved (the host grew or parked them) drops them
    auto [it, fresh] = host_seen_.try_emplace(c.state, c.caches);
    if (fresh || it->second == c.caches) return;
    it->second = c.caches;
    if (fast_->kda_graphs.captures == 0) return;
    cudaDeviceSynchronize();   // (another conversation's step may still run one)
    fast_->kda_graphs.clear();
    ++fast_->kda_graphs.invalidations;
    host_seen_.clear();
    host_seen_.emplace(c.state, c.caches);
}

void Glm5Model::host_route_clear() {
    if (fast_->md.route_err_d == nullptr) return;
    cudaMemsetAsync(fast_->md.route_err_d, 0, sizeof(int), fast_->cs);
    if (cudaStreamSynchronize(fast_->cs) == cudaSuccess && fast_->route_error_h) *fast_->route_error_h = 0;
}

// The recurrent states back through the window's record: the states as they were before the window under way
// (rec_bak, host_win_issue's restore point), one copy a layer - host_win_commit's copy-back without the replay.
// A window that ran and was never committed leaves the states past the position mark's position; every path that
// binds or opens a conversation rolls them back first and clears the mark's window (SAGUARO_GLM_HOST_DRAFT_BATCH;
// PLAN-glm-draft-batch-144 item 4, docs/design/IK2-ON-HOST.md's hosted_rollback).  Nothing to roll back with no
// KDA layers or no record.
void Glm5Model::host_win_rollback(const HostConv& c, cudaStream_t s) {
    if (c.n_kda <= 0 || c.rec_bak == nullptr) return;
    int64_t kin_of = 0;
    for (int il = l0_; il < l1_; ++il) {
        if (!g_.is_recr(il)) continue;
        cudaMemcpyAsync(c.state + c.kda_S[(size_t) il], c.rec_bak + kin_of * c.run_floats,
                        (size_t) c.run_floats * sizeof(float), cudaMemcpyDeviceToDevice, s);
        ++kin_of;
    }
}

bool Glm5Model::host_bind_part(const HostState& s, int64_t pos, std::string& err) {
    const std::string who = "glm host: CUDA" + std::to_string(dev_) + ": ";
    HostConv c;
    if (!host_open(s, pos, c, err)) return false;
    cudaSetDevice(dev_);
    const uint64_t fixed = host_part().fixed_bytes;
    if (pos > 0) {
        HostMark m;
        if (cudaMemcpy(&m, (char*) s.fixed + fixed - kHostMarkBytes, sizeof m, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = who + "the conversation's position could not be read";
            return false;
        }
        if (!stands_at(m, pos, err)) {
            err = who + err;
            return false;
        }
        if (glmhost::win_step(host_draft_batch_on(), m.win) == glmhost::WinStep::rollback) {
            // (item 4: a verify window ran over this conversation and was never committed - the recurrent states
            // stand past pos until rolled back through the window's record, and the mark's window is cleared)
            host_win_rollback(c, fast_->cs);
            const HostMark cleared{kHostMagic, pos, -1};
            cudaMemcpy((char*) s.fixed + fixed - kHostMarkBytes, &cleared, sizeof cleared, cudaMemcpyHostToDevice);
        }
    }
    host_use(c);
    if (pos == 0) cudaMemsetAsync(s.fixed, 0, (size_t) fixed, fast_->cs);
    if (pos == 0 || host_failed_) host_route_clear();
    host_failed_ = false;
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = who + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Glm5Model::host_bind(const std::vector<HostState>& parts, int64_t pos, std::string& err) {
    if (!host_quiet(err)) return false;   // (a read lends the pool's slots and takes the parts' scratch)
    size_t i = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++i) {
        if (!m->host_state_ || m->fast_ == nullptr || !m->el_.empty() || !m->seq_.empty() || m->kv_ != nullptr ||
            (m->mtp_il_ >= 0 && m->host_drafts_ == 0) || i >= parts.size()) {
            err = "glm host: the engine was not loaded for the host's state";
        } else if (m->host_bind_part(parts[i], pos, err)) {
            continue;
        }
        std::string ignored;
        (void) host_unbind(false, ignored);
        return false;
    }
    cudaSetDevice(dev_);
    return true;
}

bool Glm5Model::host_unbind(bool ok, std::string& err) {
    const int64_t pos = pos_;
    bool good = true;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->state_ == nullptr) continue;
        cudaSetDevice(m->dev_);
        // the host may move or free the regions once this returns, and a prompt read also works on its helpers' streams
        cudaError_t e = cudaDeviceSynchronize();
        HostMark k;
        k.magic = kHostMagic;
        k.pos = ok ? pos : -1;   // (a call that failed left the recurrent states anywhere)
        k.win = -1;              // (the conversation leaves the bound state: no window under way)
        if (e == cudaSuccess)
            e = cudaMemcpy((char*) m->state_ + m->state_bytes_ - kHostMarkBytes, &k, sizeof k, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaGetLastError();
            if (good && ok) err = "glm host: CUDA" + std::to_string(m->dev_) + ": " + cudaGetErrorString(e);
            good = false;
        }
        m->host_drop();
        m->host_failed_ = !ok || e != cudaSuccess;
    }
    cudaSetDevice(dev_);
    return good;
}

bool Glm5Model::host_read_end(const std::vector<HostState>& parts, bool ok, std::string& err) {
    // The read's end (unit 7): the read ran beside steps on its own thread, so the bound row (state_) may be
    // another conversation's by now - the mark goes to the read's own regions, at the position each part's
    // prefill_finish left (pos_), and a row still bound as the read's is let go as host_unbind would.
    size_t i = 0;
    bool good = true;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++i) {
        if (i >= parts.size() || parts[i].fixed == nullptr) {
            if (good && ok) err = "glm host: the read's regions do not match the layout (" +
                                  std::to_string(parts.size()) + " parts)";
            good = false;
            continue;
        }
        const uint64_t fixed = m->host_part().fixed_bytes;
        cudaSetDevice(m->dev_);
        // the host may move or free the regions once this returns, and steps under way may still be on the devices
        cudaError_t e = cudaDeviceSynchronize();
        HostMark k;
        k.magic = kHostMagic;
        k.pos = ok ? m->pos_ : -1;   // (a failed read left the recurrent states anywhere)
        if (e == cudaSuccess)
            e = cudaMemcpy((char*) parts[i].fixed + fixed - kHostMarkBytes, &k, sizeof k, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaGetLastError();
            if (good && ok) err = "glm host: CUDA" + std::to_string(m->dev_) + ": " + cudaGetErrorString(e);
            good = false;
        }
        if (m->state_ == parts[i].fixed) m->host_drop();   // (the read's row is still the bound one: let go)
        m->host_failed_ = !ok || e != cudaSuccess;
    }
    cudaSetDevice(dev_);
    return good;
}

bool Glm5Model::host_logits(float* dst, bool on_device, std::string& err) {
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    cudaSetDevice(tail->dev_);
    cudaError_t e = cudaMemcpyAsync(dst, tail->sc_ + tail->sc_logits, (size_t) g_.n_vocab * sizeof(float),
                                    on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, tail->fast_->cs);
    if (e == cudaSuccess) e = cudaStreamSynchronize(tail->fast_->cs);
    if (e != cudaSuccess) {
        cudaGetLastError();
        err = std::string("glm host: the logits: ") + cudaGetErrorString(e);
    }
    cudaSetDevice(dev_);
    return e == cudaSuccess;
}

// ---- the step

// Rows [at, at + n) of the lane's step through every part.  One row goes through the token path's layers, several
// through the batched ones; the rest is the same for both.
bool Glm5Model::host_issue(HostLane& L, const std::vector<HostRow>& rows, int at, int n, bool on_device, std::string& err) {
    const int64_t hop = (int64_t) g_.hc * g_.n_embd;
    int32_t tokens[gf::kMaxMvNt];
    for (int i = 0; i < n; ++i) tokens[i] = rows[(size_t) (at + i)].token;
    const auto bind = [&](Glm5Model& m, RowSeq* rw) {
        HostLane::Part& P = L.part[(size_t) m.part_];
        for (int i = 0; i < n; ++i) {
            const HostConv& c = P.row[(size_t) (at + i)];
            RowSeq r;
            r.seq = at + i;
            r.state = c.state;
            r.p = c.pos;
            r.ring = m.ik_ring_;
            r.kda_S = &c.kda_S;
            r.kda_conv = &c.kda_conv;
            r.dsa_lat = &c.dsa_lat;
            r.dsa_lat_host = &c.dsa_lat_host;
            r.lat_split = c.split;
            r.dsa_ik = &c.dsa_ik;
            r.dsa_ig = &c.dsa_ig;
            r.dsa_pool = &c.dsa_pool;
            r.pool = c.state;
            r.Rc = r.res = c.state;
            r.Ro = c.state + hop;
            r.emb_h = P.emb_h + (int64_t) (at + i) * g_.n_embd;
            r.hop_h = P.hop_h + (int64_t) (at + i) * hop;
            r.ev_hop = P.ev_hop[(size_t) (at + i)];
            rw[i] = r;
        }
        return true;
    };
    const auto layers = [&](Glm5Model& m, RowSeq* rw) {
        if (n > 1) return m.rows_layers(rw, n, err);
        m.host_use(L.part[(size_t) m.part_].row[(size_t) at]);
        m.pos_ = rw[0].p + 1;   // (as multi_issue: past the token the layers write)
        return m.fast_layers(rw[0].p, m.part_ > 0, err);
    };
    RowSeq rw[gf::kMaxMvNt];
    Glm5Model* tail = nullptr;
    if (!rows_pass(bind, layers, tokens, n, rw, tail, err)) return false;
    cudaSetDevice(tail->dev_);
    if (!(n > 1 ? tail->rows_head(rw, nullptr, n, err) : tail->token_head(err))) return false;
    // (the next group's head writes the same rows: the copies go right behind this one's)
    const float* const from = n > 1 ? tail->rows_->logits : tail->sc_ + tail->sc_logits;
    for (int i = 0; i < n; ++i)
        cudaMemcpyAsync(rows[(size_t) (at + i)].logits, from + (size_t) i * (size_t) g_.n_vocab,
                        (size_t) g_.n_vocab * sizeof(float),
                        on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, tail->fast_->cs);
    return true;
}

bool Glm5Model::host_begin(int lane, const std::vector<HostRow>& rows, bool on_device, std::string& err) {
    const int n = (int) rows.size();
    if (!host_state_ || fast_ == nullptr || lane < 0 || lane >= host_lanes() || n < 1) {
        err = "glm host: a step of " + std::to_string(n) + " rows in lane " + std::to_string(lane) + " of " +
              std::to_string(host_lanes());
        return false;
    }
    if ((int) host_lane_.size() < host_lanes()) host_lane_.resize((size_t) host_lanes(), nullptr);
    if (host_lane_[(size_t) lane] == nullptr) host_lane_[(size_t) lane] = new HostLane();
    HostLane& L = *host_lane_[(size_t) lane];
    if (L.busy) {
        err = "glm host: lane " + std::to_string(lane) + " still has a step under way";
        return false;
    }
    if (!host_reserve(L, n, err)) return false;
    bool idle = true;
    for (const HostLane* o : host_lane_) idle = idle && (o == nullptr || !o->busy || o->settled);
    // between steps, the devices idle: finished promotions go live, as the token path does before every token; with
    // steps always under way, every 32 rounds of them
    if (!idle && ++host_steps_ >= 32 * host_lanes()) {
        if (!host_quiet(err)) return false;
        idle = true;
    }
    if (idle) {
        host_steps_ = 0;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            cudaSetDevice(m->dev_);
            if (m->host_failed_) m->host_route_clear();
            m->host_failed_ = false;
        }
        if (!multi_boundary(err)) return false;
    }
    L.n = n;
    L.settled = false;
    L.failed.clear();
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        L.part[k].sent = false;
        for (int i = 0; i < n; ++i) {
            const HostRow& r = rows[(size_t) i];
            if (k >= r.parts.size() || !m->host_open(r.parts[k], r.pos, L.part[k].row[(size_t) i], err)) {
                if (err.empty()) err = "glm host: a row without its regions on every card";
                return false;
            }
            if (!host_step_fits(r.pos, L.part[k].row[(size_t) i].cells, m->max_ctx_)) {
                err = "glm host: a step at " + std::to_string(r.pos) + " passes the conversation's cells";
                return false;
            }
        }
    }
    // from here on the rows' states are written: a failure marks them (host_settle)
    const uint64_t mark_at = kHostMarkBytes;
    const bool roll = host_draft_batch_on();
    k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        P.sent = true;
        cudaSetDevice(m->dev_);
        const uint64_t fixed = m->host_part().fixed_bytes;
        for (int i = 0; i < n; ++i) {
            char* const S = (char*) P.row[(size_t) i].state;
            P.now[i].magic = kHostMagic;
            P.now[i].pos = rows[(size_t) i].pos + 1;
            P.now[i].win = -1;
            if (rows[(size_t) i].pos > 0) {
                if (roll) {
                    // (item 4: read synchronously - a window under way is undone before this step's layers are
                    // queued below, which an async read could not decide in time.  A failed read poisons the mark
                    // (magic 0) so host_settle's stands_at refuses the step, as a garbage async read would.)
                    if (cudaMemcpy(P.was + i, S + fixed - mark_at, sizeof(HostMark), cudaMemcpyDeviceToHost) !=
                        cudaSuccess) {
                        cudaGetLastError();
                        P.was[i] = HostMark{};
                    } else if (glmhost::win_step(roll, P.was[i].win) == glmhost::WinStep::rollback) {
                        m->host_win_rollback(P.row[(size_t) i], m->fast_->cs);
                    }
                } else {
                    cudaMemcpyAsync(P.was + i, S + fixed - mark_at, sizeof(HostMark), cudaMemcpyDeviceToHost,
                                    m->fast_->cs);
                }
            } else {
                P.was[i] = HostMark{kHostMagic, 0};
                cudaMemsetAsync(S, 0, (size_t) fixed, m->fast_->cs);
            }
        }
    }
    struct ProfOff {   // (the token path's profiler collects one token's marks at a time)
        std::vector<std::pair<FastState*, bool>> was;
        ~ProfOff() { for (auto& w : was) w.first->prof_on = w.second; }
    } prof_off;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        prof_off.was.emplace_back(m->fast_, m->fast_->prof_on);
        m->fast_->prof_on = false;
    }
    bool ok = true;
    for (int at = 0; ok && at < n; at += host_rows_) ok = host_issue(L, rows, at, std::min(host_rows_, n - at), on_device, err);
    k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        cudaSetDevice(m->dev_);
        const uint64_t fixed = m->host_part().fixed_bytes;
        for (int i = 0; ok && i < n; ++i)
            cudaMemcpyAsync((char*) P.row[(size_t) i].state + fixed - mark_at, P.now + i, sizeof(HostMark),
                            cudaMemcpyHostToDevice, m->fast_->cs);
        cudaEventRecord(P.done, m->fast_->cs);
        m->host_drop();   // (what is queued holds its own addresses)
    }
    cudaSetDevice(dev_);
    if (const cudaError_t e = cudaGetLastError(); ok && e != cudaSuccess) {
        err = std::string("glm host: a step: ") + cudaGetErrorString(e);
        ok = false;
    }
    if (!ok) {
        L.failed = err;
        host_settle(L);
        return false;
    }
    L.busy = true;
    return true;
}

// Waits for the lane's step on every part and checks it; a failed one leaves states that serve nothing but position 0.
void Glm5Model::host_settle(HostLane& L) {
    std::string& err = L.failed;
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        cudaSetDevice(m->dev_);
        std::string e;
        if (!glmfast::wait_event(L.part[k].done, "glm host step", e) && err.empty()) err = e;
        if (err.empty()) (void) m->fast_->route_ok(err);
    }
    if (err.empty() && gf::launch_errors() > 0)
        err = "glm host: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
    for (size_t p = 0; err.empty() && p < L.part.size(); ++p)
        for (int i = 0; err.empty() && i < L.n; ++i)
            if (!stands_at(L.part[p].was[i], L.part[p].row[(size_t) i].pos, err)) err = "glm host: " + err;
    L.settled = true;
    if (!err.empty()) {
        k = 0;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
            m->host_failed_ = true;
            if (!L.part[k].sent) continue;
            cudaSetDevice(m->dev_);
            const uint64_t fixed = m->host_part().fixed_bytes;
            const HostMark none{kHostMagic, -1};
            for (int i = 0; i < L.n; ++i)
                cudaMemcpy((char*) L.part[k].row[(size_t) i].state + fixed - kHostMarkBytes, &none, sizeof none,
                           cudaMemcpyHostToDevice);
        }
        cudaGetLastError();
    }
    cudaSetDevice(dev_);
}

bool Glm5Model::host_landed(int lane) const {
    if (lane < 0 || lane >= (int) host_lane_.size() || host_lane_[(size_t) lane] == nullptr) return true;
    const HostLane& L = *host_lane_[(size_t) lane];
    if (!L.busy || L.settled) return true;
    for (const HostLane::Part& P : L.part)
        if (cudaEventQuery(P.done) == cudaErrorNotReady) return false;
    return true;
}

bool Glm5Model::host_finish(int lane, std::string& err) {
    if (lane < 0 || lane >= (int) host_lane_.size() || host_lane_[(size_t) lane] == nullptr) return true;
    HostLane& L = *host_lane_[(size_t) lane];
    if (!L.busy) return true;
    if (!L.settled) host_settle(L);
    L.busy = false;
    if (L.failed.empty()) return true;
    err = L.failed;
    return false;
}

bool Glm5Model::host_quiet(std::string& err) {
    (void) err;   // (a failed step is reported by its own host_finish)
    for (HostLane* L : host_lane_)
        if (L != nullptr && L->busy && !L->settled) host_settle(*L);
    return true;
}

// Pinned buffers for n rows of a lane, on every part.
bool Glm5Model::host_reserve(HostLane& L, int n, std::string& err) {
    if (n <= L.cap) return true;
    host_lane_free(L);
    L.part.resize((size_t) n_parts_);
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        cudaSetDevice(m->dev_);
        P.row.resize((size_t) n);
        P.ev_hop.assign((size_t) n, nullptr);
        bool ok = cudaHostAlloc((void**) &P.was, (size_t) n * sizeof(HostMark), cudaHostAllocPortable) == cudaSuccess &&
                  cudaHostAlloc((void**) &P.now, (size_t) n * sizeof(HostMark), cudaHostAllocPortable) == cudaSuccess &&
                  cudaHostAlloc((void**) &P.emb_h, (size_t) n * (size_t) g_.n_embd * sizeof(float), cudaHostAllocPortable) ==
                      cudaSuccess &&
                  cudaHostAlloc((void**) &P.hop_h, (size_t) n * (size_t) g_.hc * (size_t) g_.n_embd * sizeof(float),
                                cudaHostAllocPortable) == cudaSuccess &&
                  cudaEventCreateWithFlags(&P.done, cudaEventDisableTiming) == cudaSuccess;
        for (auto& e : P.ev_hop) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            host_lane_free(L);
            err = "glm host: a step's pinned buffers did not allocate";
            return false;
        }
    }
    cudaSetDevice(dev_);
    L.cap = n;
    return true;
}

void Glm5Model::host_lane_free(HostLane& L) {
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr && k < L.part.size(); m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        cudaSetDevice(m->dev_);
        for (void* p : {(void*) P.was, (void*) P.now, (void*) P.emb_h, (void*) P.hop_h})
            if (p != nullptr) cudaFreeHost(p);
        for (cudaEvent_t e : P.ev_hop)
            if (e != nullptr) cudaEventDestroy(e);
        if (P.done != nullptr) cudaEventDestroy(P.done);
    }
    cudaSetDevice(dev_);
    L.part.clear();
    L.cap = 0;
}

void Glm5Model::host_free() {
    std::string ignored;
    (void) host_quiet(ignored);
    for (HostLane* L : host_lane_)
        if (L != nullptr) {
            host_lane_free(*L);
            delete L;
        }
    host_lane_.clear();
    for (HostWin* W : host_win_)   // (a lane's window under way: host_window's, deleted when the engine goes)
        delete W;
    host_win_.clear();
}

void Glm5Model::host_drop() {
    state_ = nullptr;
    state_bytes_ = 0;
    host_cells_ = 0;
}

uint64_t Glm5Model::host_give(int dev, uint64_t bytes) {
    std::string ignored;
    (void) host_quiet(ignored);   // (the pool moves with nothing in flight)
    uint64_t got = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->dev_ != dev) continue;
        if (m->elp_ == nullptr) {   // (free since the load)
            const uint64_t n = std::min(bytes, m->host_spare_ - m->host_lent_);
            m->host_lent_ += n;
            got += n;
            continue;
        }
        const size_t was = m->el_budget_;
        std::string why;
        if (!m->pool_give((size_t) bytes, why)) std::fprintf(stderr, "%s\n", why.c_str());
        got += m->el_budget_ - was;
    }
    cudaSetDevice(dev_);
    return got;
}

uint64_t Glm5Model::host_take(int dev, uint64_t bytes) {
    std::string ignored;
    (void) host_quiet(ignored);   // (the pool moves with nothing in flight)
    uint64_t got = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->dev_ != dev) continue;
        if (m->elp_ == nullptr) {
            const uint64_t n = std::min(bytes, m->host_lent_);
            m->host_lent_ -= n;
            got += n;
            continue;
        }
        // (pool_take_back takes the budget past what the contexts hold: all but `bytes` of what the pool gave is held)
        const size_t gave = m->el_budget_;
        m->el_backed_ = gave - (size_t) std::min<uint64_t>(gave, bytes);
        m->pool_take_back();
        m->el_backed_ = 0;
        got += gave - m->el_budget_;
    }
    cudaSetDevice(dev_);
    return got;
}

// ---- the host's verify windows and the NextN block's drafts (docs/design/GLM-ON-HOST.md unit 4)
//
// host_drafts() on: a decode step is a verify window - every conversation's anchor and its drafts through the batched
// rows, one conversation's rows consecutive at consecutive positions so its recurrent states run forward in row order
// (the rows' per-row KDA, rows_layers' dup rule).  The window's record - each recurrent layer's states before it and
// its rows' KDA inputs - and, on the part holding the NextN block, its two indexer rings and the rows' trunk hidden
// states, stand in the conversation's fixed part (host_open's rec_bak / rec_kin / mtp_ik / mtp_ig / hx), so a park
// carries them and the commit's replay (host_win_commit) and the drafts (host_draft_run) read them from there.  The
// host keeps the width, samples and accepts (runtime/sched's host loop); the engine runs the window, rolls the
// recurrent states back to the kept rows and drafts.  A window runs to completion within its call (the host loop's one
// thread drives begin / finish / keep and the drafter's propose), so the record and the working buffers need no
// cross-call lifetime.  A drafter that erred hands back no drafts - the host verifies without them, which ends no
// answer.

bool Glm5Model::host_draft_alloc(std::string& err) {
    if (host_drafts_ <= 0) return true;
    const Glm5Geometry& g = g_;
    const int64_t E = g.n_embd, hcE = (int64_t) g.hc * g.n_embd;
    const size_t R = (size_t) rows_max();
    cudaSetDevice(dev_);
    const auto fail = [&](const std::string& what) {
        err = "glm host: CUDA" + std::to_string(dev_) + ": the verify window's " + what + " did not allocate";
        return false;
    };
    // the window's rows: their residual pairs (device), their token embeddings and the residual on its way to the next
    // part (pinned), one hop event a row, and the window's end event
    if (cudaMalloc((void**) &hw_res, R * 2 * (size_t) hcE * sizeof(float)) != cudaSuccess ||
        cudaHostAlloc((void**) &hw_emb_h, R * (size_t) E * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &hw_hop_h, R * (size_t) hcE * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
        cudaEventCreateWithFlags(&hw_done, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return fail("working buffers");
    }
    hw_ev_hop.assign(R, nullptr);
    for (size_t i = 0; i < R; ++i)
        if (cudaEventCreateWithFlags(&hw_ev_hop[i], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return fail("the rows' hop events");
        }
    // the commit's replay scratch (host_win_commit's), as mtpw_setup's
    int n_kda = 0;
    for (int il = l0_; il < l1_; ++il)
        if (g.is_recr(il)) ++n_kda;
    if (n_kda > 0 && fast_ != nullptr && fast_->rep == nullptr &&
        cudaMalloc((void**) &fast_->rep, (size_t) gf::kKdaLayers * 5 * g.d_inner() * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        fast_->rep = nullptr;
        return fail("the commit's replay scratch");
    }
    // the NextN block's draft rows and the chain's hidden state (the part holding the block)
    if (mtp_il_ >= 0) {
        hd_slots_ = std::max(1, host_rows_);
        const size_t S = (size_t) hd_slots_;
        const size_t q2 = (size_t) (2 * E / 32) * 36;
        // the two pinned buffers hold one row while one conversation drafts at a time (host_draft_run's chain) and a
        // group's rows while they are batched (host_draft_batch_run, SAGUARO_GLM_HOST_DRAFT_BATCH): the device rows
        // (hd_demb / hd_mh / hd_dh / hd_catq) are hd_slots_ of them either way
        const size_t pinned = host_draft_batch_on() ? S : (size_t) 1;
        if (cudaMalloc((void**) &hd_demb, S * (size_t) E * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &hd_mh, S * (size_t) E * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &hd_dh, S * (size_t) E * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &hd_catq, S * q2) != cudaSuccess ||
            cudaHostAlloc((void**) &hd_cemb, pinned * (size_t) host_draft_width() * (size_t) E * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &hd_demb_h, pinned * (size_t) E * sizeof(float), cudaHostAllocPortable) !=
                cudaSuccess) {
            cudaGetLastError();
            return fail("the NextN block's draft buffers");
        }
    }
    const bool batched = mtp_il_ >= 0 && host_draft_batch_on();
    // (the groups' note is a std::string built here and passed as c_str(): a string object itself must never reach
    // fprintf's %s - clang's -Wnon-pod-varargs refuses it, and the bytes of the object are not a char*)
    const std::string groups = batched
                                   ? " - one call drafts a step's conversations together, in groups of " +
                                         std::to_string(std::max(1, host_rows_)) + " rows (SAGUARO_GLM_HOST_DRAFT_BATCH)"
                                   : std::string();
    std::fprintf(stderr, "glm host: CUDA%d verify windows of %d rows (%d drafts), %d rows a group: the window's and the "
                         "drafts' working buffers%s%s\n",
                 dev_, host_draft_width(), host_drafts_, rows_max(),
                 mtp_il_ >= 0 ? " and the NextN block's draft rows" : "", groups.c_str());
    return true;
}

void Glm5Model::host_draft_free() {
    // the commit's replay scratch (host_draft_alloc's; win_free frees it too on a live engine - whoever gets here
    // first nulls it, and cudaFree of null is none)
    if (fast_ != nullptr && fast_->rep != nullptr) {
        cudaSetDevice(dev_);
        cudaFree(fast_->rep);
        fast_->rep = nullptr;
    }
    if (hw_res == nullptr && hw_emb_h == nullptr && hd_demb == nullptr) return;
    cudaSetDevice(dev_);
    for (void* p : {(void*) hw_res, (void*) hd_demb, (void*) hd_mh, (void*) hd_dh, (void*) hd_catq})
        if (p != nullptr) cudaFree(p);
    for (void* p : {(void*) hw_emb_h, (void*) hw_hop_h, (void*) hd_cemb, (void*) hd_demb_h})
        if (p != nullptr) cudaFreeHost(p);
    for (cudaEvent_t e : hw_ev_hop)
        if (e != nullptr) cudaEventDestroy(e);
    if (hw_done != nullptr) cudaEventDestroy(hw_done);
    hw_res = hw_emb_h = hw_hop_h = nullptr;
    hw_ev_hop.clear();
    hw_done = nullptr;
    hd_demb = hd_mh = hd_dh = hd_cemb = hd_demb_h = nullptr;
    hd_catq = nullptr;
    hd_slots_ = 0;
    cudaSetDevice(dev_);
}

bool Glm5Model::host_win_ok(std::string& err) const {
    if (host_drafts_ <= 0) {
        err = "glm host: host_drafts() is off - no verify window";
        return false;
    }
    const Glm5Model* last = this;
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->fast_ == nullptr || m->rows_ == nullptr || m->hw_res == nullptr) {
            err = "glm host: the verify window's buffers are not allocated";
            return false;
        }
        // the window's KDA rows and the commit's replay are built for a KDA head_dim of 128 - the per-row kernels and
        // the batched ones refuse any other without launching (glm_fast.cu's kda_rec / kda_layers, as the program's
        // mtpw_commit and the prompt path do) - so the window refuses it rather than leave the states and the
        // position mark disagreeing
        if (m->g_.kda_head_dim != 128) {
            for (int il = m->l0_; il < m->l1_; ++il)
                if (m->g_.is_recr(il)) {
                    err = "glm host: the verify window's KDA replay is built for a KDA head_dim of 128";
                    return false;
                }
        }
        last = m;
    }
    if (last->mtp_il_ < 0 || last->fast_->mtpc.cap <= 0 || last->fast_->mtp_tok == nullptr) {
        err = "glm host: the NextN (MTP) block is not loaded";
        return false;
    }
    return true;
}

bool Glm5Model::host_win_issue(HostWin& W, const std::vector<HostRow>& rows, bool on_device, std::string& err) {
    const int n = (int) rows.size();
    const int width = W.width;
    const int64_t E = g_.n_embd;
    const int64_t hcE = (int64_t) g_.hc * g_.n_embd;
    std::vector<Glm5Model*> parts;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) parts.push_back(m);
    const int n_parts = (int) parts.size();
    const int per_group = std::max(1, rows_max() / width);   // a group's rows (width each) fit rows_max()
    std::string e;
    for (int g0 = 0; g0 < n; g0 += per_group) {
        const int g1 = std::min(n, g0 + per_group);
        const int n_conv = g1 - g0;
        const int n_win = n_conv * width;
        // every conversation's regions on every part
        std::vector<std::vector<HostConv>> convs((size_t) n_parts, std::vector<HostConv>((size_t) n_conv));
        for (int k = 0; k < n_parts; ++k)
            for (int c = 0; c < n_conv; ++c) {
                const HostRow& r = rows[(size_t) (g0 + c)];
                if (!parts[(size_t) k]->host_open(r.parts[(size_t) k], r.pos, convs[(size_t) k][(size_t) c], e)) {
                    err = e;
                    return false;
                }
                // the window writes cells pos .. pos + width - 1 (its DSA rows and the drafts' pooled keys): the
                // same refusal host_begin makes for a step's one row
                if (!host_step_fits(r.pos + width - 1, convs[(size_t) k][(size_t) c].cells, parts[(size_t) k]->max_ctx_)) {
                    err = "glm host: a verify window at " + std::to_string(r.pos) + " of " + std::to_string(width) +
                          " rows passes the conversation's cells";
                    return false;
                }
                if (host_draft_batch_on()) {
                    // (item 4: a window under way from an earlier call is undone before this window's record is
                    // taken - the bind lambda below copies the states as they stand into rec_bak.  Only the window
                    // at this very anchor is undone; one at another position leaves the states anywhere and the
                    // mark says so (host_window's, or host_settle's {magic, -1}))
                    Glm5Model* mp = parts[(size_t) k];
                    cudaSetDevice(mp->dev_);
                    const uint64_t fx = mp->host_part().fixed_bytes;
                    HostMark mk;
                    if (cudaMemcpy(&mk, (char*) convs[(size_t) k][(size_t) c].state + fx - kHostMarkBytes, sizeof mk,
                                   cudaMemcpyDeviceToHost) == cudaSuccess &&
                        mk.magic == kHostMagic && mk.win == r.pos &&
                        glmhost::win_step(true, mk.win) == glmhost::WinStep::rollback)
                        mp->host_win_rollback(convs[(size_t) k][(size_t) c], mp->fast_->cs);
                    cudaGetLastError();
                }
            }
        int32_t tokens[gf::kMaxMvNt];
        for (int gi = 0; gi < n_win; ++gi) tokens[gi] = rows[(size_t) (g0 + gi / width)].toks[gi % width];
        const auto bind = [&](Glm5Model& m, RowSeq* rw) {
            const size_t k = (size_t) m.part_;
            // the recurrent states as they were before the window (the commit's restore point), one copy a conversation
            for (int c = 0; c < n_conv; ++c) {
                const HostConv& cc = convs[k][(size_t) c];
                if (cc.n_kda == 0) continue;
                int kin_of = 0;
                for (int il = m.l0_; il < m.l1_; ++il) {
                    if (!m.g_.is_recr(il)) continue;
                    cudaMemcpyAsync(cc.rec_bak + (size_t) kin_of * (size_t) cc.run_floats,
                                    cc.state + cc.kda_S[(size_t) il], (size_t) cc.run_floats * sizeof(float),
                                    cudaMemcpyDeviceToDevice, m.fast_->cs);
                    ++kin_of;
                }
            }
            for (int gi = 0; gi < n_win; ++gi) {
                const int c = gi / width, t = gi % width;
                const HostRow& r = rows[(size_t) (g0 + c)];
                const HostConv& cc = convs[k][(size_t) c];
                RowSeq q;
                q.seq = r.conv;
                q.state = cc.state;
                q.p = r.pos + t;
                q.ring = m.ik_ring_;
                q.kda_S = &cc.kda_S;
                q.kda_conv = &cc.kda_conv;
                q.dsa_lat = &cc.dsa_lat;
                q.dsa_lat_host = &cc.dsa_lat_host;
                q.lat_split = cc.split;
                q.dsa_ik = &cc.dsa_ik;
                q.dsa_ig = &cc.dsa_ig;
                q.dsa_pool = &cc.dsa_pool;
                q.pool = cc.state;
                q.res = m.hw_res + (size_t) gi * 2 * (size_t) hcE;
                q.Rc = q.res;
                q.Ro = q.res + hcE;
                q.kin = width > 1 ? cc.rec_kin : nullptr;
                q.kin_t = t;
                q.emb_h = m.hw_emb_h + (size_t) gi * (size_t) E;
                q.hop_h = m.hw_hop_h + (size_t) gi * (size_t) hcE;
                q.ev_hop = m.hw_ev_hop[(size_t) gi];
                rw[gi] = q;
            }
            return true;
        };
        const auto layers = [&](Glm5Model& m, RowSeq* rw) { return m.rows_layers(rw, n_win, e); };
        RowSeq rw[gf::kMaxMvNt];
        Glm5Model* tail = nullptr;
        if (!rows_pass(bind, layers, tokens, n_win, rw, tail, e)) {
            err = e;
            return false;
        }
        if (!tail->rows_head(rw, nullptr, n_win, e)) {   // (null: the host samples, the engine picks nothing)
            err = e;
            return false;
        }
        // the window's logits and the rows' trunk hidden states (the NextN block drafts from them)
        cudaSetDevice(tail->dev_);
        cudaStream_t s = tail->fast_->cs;
        for (int gi = 0; gi < n_win; ++gi) {
            const int c = gi / width, t = gi % width;
            cudaMemcpyAsync(rows[(size_t) (g0 + c)].logits + (size_t) t * (size_t) g_.n_vocab,
                            glmrows::row_at(tail->rows_->logits, g_.n_vocab, gi),
                            (size_t) g_.n_vocab * sizeof(float),
                            on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, s);
        }
        for (int c = 0; c < n_conv; ++c) {
            const HostConv& cc = convs.back()[(size_t) c];
            if (cc.hx == nullptr) continue;
            cudaMemcpyAsync(cc.hx, glmrows::row_at(tail->rows_->head_x, E, c * width),
                            (size_t) width * (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
        }
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            err = std::string("glm host: a verify window: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool Glm5Model::host_window(int lane, const std::vector<HostRow>& rows, bool on_device, std::string& err) {
    if (!host_win_ok(err)) return false;
    const int n = (int) rows.size();
    const int width = host_draft_width();
    if (lane < 0 || lane >= host_lanes() || n < 1) {
        err = "glm host: a verify window of " + std::to_string(n) + " rows in lane " + std::to_string(lane) + " of " +
              std::to_string(host_lanes());
        return false;
    }
    for (const HostRow& r : rows)
        if (r.width != width || r.toks == nullptr || r.logits == nullptr) {
            err = "glm host: a window's row does not carry its " + std::to_string(width) + " tokens and logits";
            return false;
        }
    if ((int) host_win_.size() < host_lanes()) host_win_.resize((size_t) host_lanes(), nullptr);
    if (host_win_[(size_t) lane] == nullptr) host_win_[(size_t) lane] = new HostWin();
    HostWin& W = *host_win_[(size_t) lane];
    if (W.busy) {
        err = "glm host: lane " + std::to_string(lane) + " still has a window under way";
        return false;
    }
    W.width = width;
    W.rows.clear();
    for (const HostRow& r : rows) W.rows.push_back(HostWinRow{r.conv, r.pos, r.width, r.parts});
    W.busy = true;
    // a window that failed leaves the recurrent states anywhere past the mark (its rows ran): mark them as
    // host_settle does for a failed step, so the next bind serves nothing but a new start.  Rows whose regions
    // did not open never ran on that part (host_win_issue opens a whole group before it runs it).
    const auto mark_none = [&] {
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            m->host_failed_ = true;
            cudaSetDevice(m->dev_);
            const uint64_t fixed = m->host_part().fixed_bytes;
            for (const HostRow& r : rows) {
                if ((size_t) m->part_ >= r.parts.size()) continue;
                HostConv c;
                std::string e;
                if (!m->host_open(r.parts[(size_t) m->part_], r.pos, c, e)) continue;
                const HostMark none{kHostMagic, -1};
                cudaMemcpy((char*) c.state + fixed - kHostMarkBytes, &none, sizeof none, cudaMemcpyHostToDevice);
            }
        }
        cudaGetLastError();
    };
    if (!host_win_issue(W, rows, on_device, err)) {
        W.busy = false;
        W.rows.clear();
        mark_none();
        return false;
    }
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    cudaSetDevice(tail->dev_);
    if (const cudaError_t ce = cudaStreamSynchronize(tail->fast_->cs); ce != cudaSuccess) {
        cudaGetLastError();
        err = std::string("glm host: a verify window: ") + cudaGetErrorString(ce);
        W.busy = false;
        W.rows.clear();
        mark_none();
        return false;
    }
    // the window ran to completion within this call: record it for the conversation's next proposal (host_commit
    // fills in how many rows were kept).  After the sync, so a failed window records nothing - a record without
    // kept rows (keep == 0) must never stand on an anchor (host_draft_run takes it for none).
    for (const HostRow& r : rows)
        host_draft_[(uint64_t) r.conv] = HostDraftRec{(uint64_t) r.conv, r.pos, 0, width, true};
    // (item 4, SAGUARO_GLM_HOST_DRAFT_BATCH: the mark records the window under way - the recurrent states stand
    // past r.pos (the window ran) until host_commit's replay or a rollback (host_win_rollback) puts them back at
    // it, and every path that binds or opens the conversation rolls them back first.  Off (the default) the mark
    // is left as it is and nothing reads the window.)
    if (host_draft_batch_on()) {
        for (const HostRow& r : rows) {
            for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
                if ((size_t) m->part_ >= r.parts.size()) continue;
                cudaSetDevice(m->dev_);
                HostConv c;
                std::string e;
                if (!m->host_open(r.parts[(size_t) m->part_], r.pos, c, e)) continue;
                const HostMark wm{kHostMagic, r.pos, r.pos};
                cudaMemcpy((char*) c.state + m->host_part().fixed_bytes - kHostMarkBytes, &wm, sizeof wm,
                           cudaMemcpyHostToDevice);
            }
        }
        cudaGetLastError();
    }
    return true;
}

bool Glm5Model::host_win_commit(HostWin& W, std::span<const int> keeps, std::string& err) {
    const int width = W.width;
    std::vector<Glm5Model*> parts;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) parts.push_back(m);
    for (size_t i = 0; i < W.rows.size(); ++i) {
        const int keep = (int) (i < keeps.size() ? keeps[i] : 1);
        if (keep < 1 || keep > width) {
            err = "glm host: a window's row keeps " + std::to_string(keep) + " of its " + std::to_string(width) + " rows";
            return false;
        }
        for (size_t k = 0; k < parts.size(); ++k) {
            Glm5Model* m = parts[k];
            cudaSetDevice(m->dev_);
            cudaStream_t s = m->fast_->cs;
            HostConv c;
            if (!m->host_open(W.rows[i].parts[k], W.rows[i].pos, c, err)) return false;
            if (keep < width && c.n_kda > 0) {
                // the kept rows replayed onto the pre-window states through up to kKdaLayers layers at once - each
                // layer's arithmetic the forward pass's per-row kernels' - then the copy back to the live states
                // (mtpw_commit_part's batched replay)
                const size_t DI = (size_t) m->g_.d_inner(), sd = DI * (size_t) m->g_.kda_head_dim;
                std::vector<int> layers, kin_of;
                for (int il = m->l0_; il < m->l1_; ++il)
                    if (m->g_.is_recr(il)) {
                        layers.push_back(il);
                        kin_of.push_back((int) kin_of.size());
                    }
                FastState* F = m->fast_;
                for (int t = 0; t < keep; ++t)
                    for (size_t c0 = 0; c0 < layers.size(); c0 += gf::kKdaLayers) {
                        gf::KdaPrepArgs pa[gf::kKdaLayers];
                        gf::KdaRecArgs ra[gf::kKdaLayers];
                        const int nl = (int) std::min<size_t>(gf::kKdaLayers, layers.size() - c0);
                        for (int j = 0; j < nl; ++j) {
                            const int il = layers[(size_t) (c0 + (size_t) j)];
                            const auto& Ly = F->L[(size_t) il];
                            float* b = c.rec_bak + (size_t) kin_of[(size_t) (c0 + (size_t) j)] * (size_t) c.run_floats;
                            float* sc = F->rep + (size_t) j * 5 * DI;
                            const size_t T = (size_t) width, tt = (size_t) t;
                            float* base = c.rec_kin + m->mtpw_kin_offset(il);
                            float* rest = base + 3 * T * DI;
                            gf::KdaPrepArgs& kk = pa[(size_t) j];
                            for (int r = 0; r < 3; ++r) {
                                kk.proj[r] = base + ((size_t) r * T + tt) * DI;
                                kk.conv_w[r] = Ly.conv[r];
                                kk.out[r] = sc + (size_t) r * DI;
                            }
                            kk.conv_state = b + sd;
                            kk.fa = rest + tt * (size_t) m->g_.kda_head_dim;
                            kk.ga = rest + (T + tt) * (size_t) m->g_.kda_head_dim;
                            kk.f_b = Ly.f_b;
                            kk.g_b = Ly.g_b;
                            kk.dt_bias = Ly.dt_bias;
                            kk.ssm_a = Ly.ssm_a;
                            kk.lower_bound = m->g_.kda_lb;
                            kk.g1 = sc + 3 * DI;
                            kk.g2 = sc + 4 * DI;
                            kk.n_head = m->g_.n_head;
                            kk.head_dim = m->g_.kda_head_dim;
                            kk.d_conv = m->g_.d_conv;
                            gf::KdaRecArgs& rr = ra[(size_t) j];
                            rr.q = kk.out[0];
                            rr.k = kk.out[1];
                            rr.v = kk.out[2];
                            rr.g1 = kk.g1;
                            rr.beta_raw = rest + 2 * T * (size_t) m->g_.kda_head_dim + tt * (size_t) m->g_.n_head;
                            rr.state = b;
                            rr.g2 = kk.g2;
                            rr.norm_w = Ly.ssm_norm;
                        }
                        gf::kda_layers(pa, ra, nl, m->g_.norm_eps, s);
                    }
                for (size_t j = 0; j < layers.size(); ++j)
                    cudaMemcpyAsync(c.state + c.kda_S[(size_t) layers[j]],
                                    c.rec_bak + (size_t) kin_of[j] * (size_t) c.run_floats,
                                    (size_t) c.run_floats * sizeof(float), cudaMemcpyDeviceToDevice, s);
            }
            // the position mark: the recurrent states now stand at pos + keep (a park carries them, a restore is
            // served).  A stack mark goes synchronously, as host_unbind's and host_settle's do (the file's rule for
            // async mark writes is a pinned buffer, host_begin's P.now)
            const uint64_t fixed = m->host_part().fixed_bytes;
            HostMark mk;
            mk.magic = kHostMagic;
            mk.pos = W.rows[i].pos + keep;
            mk.win = -1;   // (the window's rows are committed: no window under way, host_window's mark cleared)
            cudaMemcpy((char*) c.state + fixed - kHostMarkBytes, &mk, sizeof mk, cudaMemcpyHostToDevice);
        }
        auto it = host_draft_.find(W.rows[i].conv);
        if (it != host_draft_.end()) it->second.keep = keep;
    }
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (const cudaError_t ce = cudaStreamSynchronize(m->fast_->cs); ce != cudaSuccess) {
            cudaGetLastError();
            err = std::string("glm host: a window's commit: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool Glm5Model::host_commit(int lane, std::span<const int> keeps, std::string& err) {
    if (lane < 0 || lane >= (int) host_win_.size() || host_win_[(size_t) lane] == nullptr) return true;
    HostWin& W = *host_win_[(size_t) lane];
    if (!W.busy) return true;
    const bool ok = host_win_commit(W, keeps, err);
    W.busy = false;
    W.rows.clear();
    return ok;
}

void Glm5Model::host_draft_forget(uint64_t conv) { host_draft_.erase(conv); }

// ---- one call drafts a step's conversations together (SAGUARO_GLM_HOST_DRAFT_BATCH; PLAN-glm-draft-batch-144
// items 1 and 3)
//
// The chain in host_draft_run below walks the step's requests one after another and each one's drafts a step at a
// time: R conversations x W steps of single-row launches, every step's id read back before the next one feeds on it.
// The old program runs the same step for the whole group at once - mtpw_draft_queue (src/core/glm_mtp_rows.cu)
// collects the conversations that draft that far and mtpw_draft_rows runs the NextN block once for all of them.  This
// is that on the host's regions: glm_draft_batch.hpp's plan says which conversations draft and which group and slot
// of the NextN block's draft buffers each takes, and the groups run here - a group's chain steps as batched rows, one
// wait a step instead of one a conversation a step.
//
// A conversation whose regions will not open sits out without holding the others (one note on stderr, as the rest of
// this file reports a refusal); a group that cannot run at all fails the call with every request's drafts at zero -
// the host's loop decodes without them, which ends no answer (models/glm's GlmDrafter::propose).
bool Glm5Model::host_draft_batch_run(const std::vector<HostDraftReq>& reqs, HostDraftOut& out, int stride,
                                     std::string& err) {
    Glm5Model* L = this;
    while (L->split_next_) L = L->split_next_.get();   // the part holding the NextN block
    const Glm5Geometry& g = L->g_;
    const int64_t E = g.n_embd;
    const int il = L->mtp_il_;
    FastState* F = L->fast_;
    RowsState* S = L->rows_;
    const auto& Ly = F->L[(size_t) il];
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) L->pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || L->pack_emb_src_ == nullptr) {
        err = "glm host: no embedding dequantizer";
        return false;
    }
    const size_t emb_row = ggml_row_size((ggml_type) L->pack_emb_type_, g.n_embd);
    const WSlot& ow = L->ws_map_.at("output.weight");
    const size_t q2 = (size_t) (2 * E / 32) * 36;
    const int width = host_draft_width();
    // (the draft buffers live on the part holding the block: the plan's groups are cut over hd_slots_ of them)
    const int slots = L->hd_slots_;
    // ---- the plan: which of the step's conversations draft, in which group and slot
    std::vector<glmhost::DraftReqFacts> facts(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
        glmhost::DraftReqFacts& f = facts[i];
        f.conv = reqs[i].conv;
        const auto rec = host_draft_.find(reqs[i].conv);
        f.have_rec = rec != host_draft_.end();
        if (f.have_rec) {
            f.rec_valid = rec->second.valid;
            f.rec_p0 = rec->second.p0;
            f.rec_keep = rec->second.keep;
        }
        f.anchor = reqs[i].anchor;
        f.max_drafts = reqs[i].max_drafts;
        f.text_len = (int64_t) reqs[i].text.size();
    }
    const glmhost::DraftPlan plan = glmhost::plan_draft_batch(facts, host_drafts_, stride, slots);
    cudaSetDevice(L->dev_);            // (the drafts' event below is made on this part's card: the serial chain in
                                       //  host_draft_run sets the device before its own, and a caller that came here
                                       //  through another part's work would otherwise make it on the wrong one)
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "glm host: the drafts' event did not create";
        return false;
    }
    bool ok = true;
    bool told = false;
    for (int grp = 0; grp < plan.groups && ok; ++grp) {
        // ---- the group's rows: the requests the plan put in it whose regions open, in the plan's order.  One that
        //      does not open sits out - it holds no buffer and no launch of the others (the call's rule, item 1)
        std::vector<int> who, want, n_out;
        std::vector<int64_t> d_p;
        std::vector<int32_t> d_tok;
        std::vector<HostConv> conv;
        std::string e;
        for (size_t i = 0; i < plan.rows.size(); ++i) {
            const glmhost::DraftRowPlan& rp = plan.rows[i];
            if (rp.sits_out || rp.group != grp) continue;
            const HostDraftReq& rq = reqs[i];
            HostConv c;
            e.clear();
            if (!L->host_open(rq.state, rq.anchor, c, e) || c.hx == nullptr) {
                if (!told) {
                    told = true;
                    std::fprintf(stderr, "glm host: CUDA%d a conversation sits out of the step's drafts: %s\n", L->dev_,
                                 e.empty() ? "its regions carry no hidden-state rows" : e.c_str());
                }
                continue;
            }
            who.push_back((int) i);
            want.push_back(rp.want);
            n_out.push_back(0);
            d_p.push_back(rp.p0 + rp.keep - 1);
            d_tok.push_back(rq.text[(size_t) (rp.p0 + rp.keep - 1)]);
            conv.push_back(c);
        }
        const int nr = (int) who.size();
        if (nr == 0) continue;
        // the rows are cut over the group's slots from row 0 up (mv_nt reads the block's rows one after another), so
        // a row that sat out above gives its slot to the next: the plan's slot names the buffer, this names the row
        cudaStream_t s = F->cs;
        std::vector<RowSeq> rr((size_t) nr);
        for (int r = 0; r < nr; ++r) {
            const HostConv& c = conv[(size_t) r];
            RowSeq& q = rr[(size_t) r];
            // a group's rows are one conversation each and their positions are not consecutive: rows_dsa takes every
            // one's run as its own (glm_rows.cu's run0), which is what the serial chain's one row always was
            q.seq = r;
            q.state = c.state;
            q.ring = L->ik_ring_;
            q.kda_S = &c.kda_S;
            q.kda_conv = &c.kda_conv;
            q.dsa_lat = &c.dsa_lat;
            q.dsa_lat_host = &c.dsa_lat_host;
            q.lat_split = c.split;
            q.dsa_ik = &c.dsa_ik;
            q.dsa_ig = &c.dsa_ig;
            q.dsa_pool = &c.dsa_pool;
            q.pool = c.state;
            q.res = q.Rc = c.state;
            q.Ro = c.state + (int64_t) g.hc * E;
            q.kv = nullptr;
            // the NextN block's DSA caches: entries p0 .. p0 + keep - 2 from the window's trunk hidden states and the
            // tokens after them (mtpw_cache_rows, bound to this conversation's regions).  no_img: the host has no
            // sequences to seat a picture in, and an interleaved text chat's empty seat clears an image chat's rows
            // before this fill reads them (glm-pictures-144's known gap 2, item 3 of this plan)
            const glmhost::DraftRowPlan& rp = plan.rows[(size_t) who[(size_t) r]];
            if (rp.keep > 1) {
                const HostDraftReq& rq = reqs[(size_t) who[(size_t) r]];
                RowSeq rb;
                rb.seq = L->cur_seq_;
                rb.state = c.state;
                rb.ring = L->ik_ring_;
                rb.dsa_lat = &c.dsa_lat;
                rb.dsa_lat_host = &c.dsa_lat_host;
                rb.lat_split = c.split;
                rb.dsa_ik = &c.dsa_ik;
                rb.dsa_ig = &c.dsa_ig;
                rb.dsa_pool = &c.dsa_pool;
                rb.pool = c.state;
                rb.kv = nullptr;
                if (!L->mtpw_cache_rows(rb, rp.p0, rp.keep - 1, c.hx, rq.text.data() + rp.p0 + 1,
                                        L->hd_cemb + (size_t) r * (size_t) width * (size_t) E, err,
                                        glmhost::kHostDraftFillSkipsImageRows)) {
                    ok = false;
                    break;
                }
            }
            // the chain's first step starts at the last kept row's hidden state and the token just written there
            cudaMemcpyAsync(L->hd_dh + (size_t) r * (size_t) E, c.hx + (size_t) (rp.keep - 1) * (size_t) E,
                            (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
        }
        if (!ok) break;
        // ---- the chain: step j of every row that drafts that far, queued together; the step's ids read back once
        int steps = 0;
        for (int r = 0; r < nr; ++r) steps = std::max(steps, want[(size_t) r]);
        for (int j = 0; j < steps && ok; ++j) {
            int idx[gf::kMaxMvNt];   // the group's row of each packed row
            RowSeq rw[gf::kMaxMvNt];
            int nj = 0;
            for (int r = 0; r < nr; ++r) {
                if (want[(size_t) r] <= j) continue;
                idx[nj] = r;
                rw[(size_t) nj] = rr[(size_t) r];
                rw[(size_t) nj].p = d_p[(size_t) r] + j;
                // (the step before it was waited for: no copy still reads the pinned row)
                tt->to_float(L->pack_emb_src_ + (size_t) d_tok[(size_t) r] * emb_row,
                             L->hd_demb_h + (size_t) r * (size_t) E, g.n_embd);
                cudaMemcpyAsync(L->hd_demb + (size_t) r * (size_t) E, L->hd_demb_h + (size_t) r * (size_t) E,
                                (size_t) E * sizeof(float), cudaMemcpyHostToDevice, s);
                ++nj;
            }
            if (nj == 0) continue;
            for (int r = 0; r < nj; ++r)
                // (a chat that drafts no further leaves the packed rows: the buffers are the group's, by idx)
                gf::mtp_in(L->hd_demb + (size_t) idx[r] * (size_t) E, L->hd_dh + (size_t) idx[r] * (size_t) E, Ly.enorm,
                           Ly.hnorm, g.norm_eps, g.n_embd, L->hd_catq + (size_t) r * q2, s);
            gf::MvJob eh = {Ly.eh.q, L->hd_catq, nullptr, L->hd_mh, nullptr, 1.0f, Ly.eh.type, (int) (2 * E), (int) E};
            if (!gf::mv_nt(&eh, 1, nj, s)) {
                err = "glm host: the drafts' eh_proj";
                ok = false;
                break;
            }
            for (int r = 0; r < nj; ++r)
                gf::rms_q8(L->hd_mh + (size_t) r * (size_t) E, nullptr, Ly.attn_norm, g.norm_eps, g.n_embd,
                           glmrows::row_at(S->x, E, r), glmrows::rowq_at(S->xq, E, r), s);
            if (!L->rows_dsa(il, rw, nj, err)) {
                ok = false;
                break;
            }
            for (int r = 0; r < nj; ++r)
                gf::rms_q8(L->hd_mh + (size_t) r * (size_t) E, glmrows::row_at(S->mixer, E, r), Ly.ffn_norm,
                           g.norm_eps, g.n_embd, glmrows::row_at(S->x, E, r), glmrows::rowq_at(S->xq, E, r), s);
            if (!L->rows_moe(il, rw, nj, err)) {
                ok = false;
                break;
            }
            for (int r = 0; r < nj; ++r)
                gf::rms_q8(L->hd_mh + (size_t) r * (size_t) E, glmrows::row_at(S->ffn, E, r), Ly.shnorm, g.norm_eps,
                           g.n_embd, glmrows::row_at(S->head_x, E, r), glmrows::rowq_at(S->head_xq, E, r), s);
            for (int r = 0; r < nj; ++r)
                cudaMemcpyAsync(L->hd_dh + (size_t) idx[r] * (size_t) E, glmrows::row_at(S->head_x, E, r),
                                (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
            gf::MvJob o = {ow.q, S->head_xq, S->head_x, S->logits, nullptr, 1.0f, ow.type, (int) E, g.n_vocab};
            if (ow.type == 0) o.w = ow.f32;
            if (!gf::mv_nt(&o, 1, nj, s)) {
                err = "glm host: the drafts' head";
                ok = false;
                break;
            }
            for (int r = 0; r < nj; ++r)
                gf::argmax(glmrows::row_at(S->logits, g.n_vocab, r), g.n_vocab, F->mtp_tok + r, s);
            // (the ids the rows that sat out above left in mtp_tok are none of this step's: only the first nj are
            //  read back, and F->mtp_tok holds 16 of them - glm_fast_path.cu's 64 bytes)
            cudaMemcpyAsync(F->mtp_tok_h, F->mtp_tok, (size_t) nj * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            cudaEventRecord(ev, s);
            if (!glmfast::wait_event(ev, "glm host drafts", err) || !F->route_ok(err)) {
                ok = false;
                break;
            }
            for (int r = 0; r < nj; ++r) {
                const int slot = idx[(size_t) r];
                // (a draft that is no token id: the token before it in its place - glmfast::draft_id, #860)
                d_tok[(size_t) slot] = glmfast::draft_id(F->mtp_tok_h[r], d_tok[(size_t) slot], g.n_vocab, "glm host");
                out.tokens[(size_t) who[(size_t) slot] * (size_t) stride + (size_t) j] = d_tok[(size_t) slot];
                ++n_out[(size_t) slot];
            }
        }
        for (int r = 0; r < nr; ++r) out.n[(size_t) who[(size_t) r]] = n_out[(size_t) r];
    }
    cudaEventDestroy(ev);
    if (!ok) {   // (item 2: a call that cannot run at all drafts nothing, and ends no request)
        for (size_t i = 0; i < reqs.size(); ++i) out.n[i] = 0;
        cudaSetDevice(dev_);
        return false;
    }
    if (gf::launch_errors() > 0)
        err = "glm host: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
    cudaSetDevice(dev_);
    return ok;
}

bool Glm5Model::host_draft_run(const std::vector<HostDraftReq>& reqs, HostDraftOut& out, std::string& err) {
    if (!host_win_ok(err)) return false;
    Glm5Model* L = this;
    while (L->split_next_) L = L->split_next_.get();   // the part holding the NextN block
    if (L->mtp_il_ < 0) {
        err = "glm host: the NextN (MTP) block is not loaded";
        return false;
    }
    const Glm5Geometry& g = L->g_;
    const int64_t E = g.n_embd;
    const int il = L->mtp_il_;
    const int stride = out.stride > 0 ? out.stride : std::max(1, host_drafts_);
    // the caller's spans: a count and a row of drafts per request (an undersized span would write past it); every
    // request's count starts at zero, so one the chain does not reach (a break below) drafts nothing
    if (out.n.size() < reqs.size() || out.tokens.size() < reqs.size() * (size_t) stride) {
        err = "glm host: the drafts' output does not hold every request's drafts";
        return false;
    }
    for (size_t i = 0; i < reqs.size(); ++i) out.n[i] = 0;
    // SAGUARO_GLM_HOST_DRAFT_BATCH (off by default): the step's requests as one call's groups below; off, the chain
    // here, one row a step, untouched
    if (host_draft_batch_on()) return host_draft_batch_run(reqs, out, stride, err);
    cudaSetDevice(L->dev_);
    cudaStream_t s = L->fast_->cs;
    FastState* F = L->fast_;
    RowsState* S = L->rows_;
    const auto& Ly = F->L[(size_t) il];
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) L->pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || L->pack_emb_src_ == nullptr) {
        err = "glm host: no embedding dequantizer";
        return false;
    }
    const size_t emb_row = ggml_row_size((ggml_type) L->pack_emb_type_, g.n_embd);
    const WSlot& ow = L->ws_map_.at("output.weight");
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "glm host: the drafts' event did not create";
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < reqs.size(); ++i) {
        const HostDraftReq& rq = reqs[i];
        auto rec = host_draft_.find(rq.conv);
        const int want = std::min(std::clamp(rq.max_drafts, 0, host_drafts_), stride);
        // no record, or one the request's anchor does not stand on, or one whose rows were never committed (keep <
        // 1: the window failed or has not been kept yet - its hx row before the first would read out of the record
        // and the request's text): no drafts (the host verifies without them)
        if (rec == host_draft_.end() || !rec->second.valid || rec->second.keep < 1 ||
            rec->second.p0 + rec->second.keep != rq.anchor || want <= 0)
            continue;
        const int64_t p0 = rec->second.p0, keep = rec->second.keep;
        const int width = rec->second.width;
        HostConv c;
        if (!L->host_open(rq.state, rq.anchor, c, err)) {
            ok = false;
            break;
        }
        if (c.hx == nullptr) {
            ok = false;
            break;
        }
        // the NextN block's DSA caches: entries p0 .. p0 + keep - 2 from the window's trunk hidden states and the
        // tokens after them (mtpw_cache_rows, bound to this conversation's regions)
        RowSeq rb;
        rb.seq = L->cur_seq_;
        rb.state = c.state;
        rb.ring = L->ik_ring_;
        rb.dsa_lat = &c.dsa_lat;
        rb.dsa_lat_host = &c.dsa_lat_host;
        rb.lat_split = c.split;
        rb.dsa_ik = &c.dsa_ik;
        rb.dsa_ig = &c.dsa_ig;
        rb.dsa_pool = &c.dsa_pool;
        rb.pool = c.state;
        rb.kv = nullptr;
        if (keep > 1) {
            const int64_t need = p0 + keep;   // text holds the tokens at 0 .. anchor - 1; the entry at p needs p + 1
            if (need > (int64_t) rq.text.size()) {
                continue;   // (the request's text does not reach the anchor: no drafts)
            }
            if (!L->mtpw_cache_rows(rb, p0, (int) (keep - 1), c.hx, rq.text.data() + p0 + 1, hd_cemb, err)) {
                ok = false;
                break;
            }
        }
        // the chain: its first step at the last kept row's hidden state and the token just written there
        float* dh = hd_dh;
        cudaMemcpyAsync(dh, c.hx + (size_t) (keep - 1) * (size_t) E, (size_t) E * sizeof(float),
                        cudaMemcpyDeviceToDevice, s);
        int32_t d_tok = rq.text[(size_t) (p0 + keep - 1)];
        const int64_t d_p = p0 + keep - 1;
        RowSeq rr;
        rr.seq = L->cur_seq_;
        rr.state = c.state;
        rr.ring = L->ik_ring_;
        rr.kda_S = &c.kda_S;
        rr.kda_conv = &c.kda_conv;
        rr.dsa_lat = &c.dsa_lat;
        rr.dsa_lat_host = &c.dsa_lat_host;
        rr.lat_split = c.split;
        rr.dsa_ik = &c.dsa_ik;
        rr.dsa_ig = &c.dsa_ig;
        rr.dsa_pool = &c.dsa_pool;
        rr.pool = c.state;
        rr.res = rr.Rc = c.state;
        rr.Ro = c.state + (int64_t) g.hc * E;
        rr.kv = nullptr;
        int n_out = 0;
        for (int j = 0; j < want && ok; ++j) {
            rr.p = d_p + j;
            tt->to_float(L->pack_emb_src_ + (size_t) d_tok * emb_row, hd_demb_h, g.n_embd);
            cudaMemcpyAsync(hd_demb, hd_demb_h, (size_t) E * sizeof(float), cudaMemcpyHostToDevice, s);
            gf::mtp_in(hd_demb, dh, Ly.enorm, Ly.hnorm, g.norm_eps, g.n_embd, hd_catq, s);
            gf::MvJob eh = {Ly.eh.q, hd_catq, nullptr, hd_mh, nullptr, 1.0f, Ly.eh.type, (int) (2 * E), (int) E};
            if (!gf::mv_nt(&eh, 1, 1, s)) {
                err = "glm host: the drafts' eh_proj";
                ok = false;
                break;
            }
            gf::rms_q8(hd_mh, nullptr, Ly.attn_norm, g.norm_eps, g.n_embd, glmrows::row_at(S->x, E, 0),
                       glmrows::rowq_at(S->xq, E, 0), s);
            if (!L->rows_dsa(il, &rr, 1, err)) {
                ok = false;
                break;
            }
            gf::rms_q8(hd_mh, glmrows::row_at(S->mixer, E, 0), Ly.ffn_norm, g.norm_eps, g.n_embd,
                       glmrows::row_at(S->x, E, 0), glmrows::rowq_at(S->xq, E, 0), s);
            if (!L->rows_moe(il, &rr, 1, err)) {
                ok = false;
                break;
            }
            gf::rms_q8(hd_mh, glmrows::row_at(S->ffn, E, 0), Ly.shnorm, g.norm_eps, g.n_embd,
                       glmrows::row_at(S->head_x, E, 0), glmrows::rowq_at(S->head_xq, E, 0), s);
            cudaMemcpyAsync(dh, glmrows::row_at(S->head_x, E, 0), (size_t) E * sizeof(float),
                            cudaMemcpyDeviceToDevice, s);
            gf::MvJob o = {ow.q, S->head_xq, S->head_x, S->logits, nullptr, 1.0f, ow.type, (int) E, g.n_vocab};
            if (ow.type == 0) o.w = ow.f32;
            if (!gf::mv_nt(&o, 1, 1, s)) {
                err = "glm host: the drafts' head";
                ok = false;
                break;
            }
            gf::argmax(glmrows::row_at(S->logits, g.n_vocab, 0), g.n_vocab, F->mtp_tok, s);
            cudaMemcpyAsync(F->mtp_tok_h, F->mtp_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            cudaEventRecord(ev, s);
            if (!glmfast::wait_event(ev, "glm host drafts", err) || !F->route_ok(err)) {
                ok = false;
                break;
            }
            // (a draft that is no token id: the token before it in its place - glmfast::draft_id, #860)
            d_tok = glmfast::draft_id(F->mtp_tok_h[0], d_tok, g.n_vocab, "glm host");
            out.tokens[i * (size_t) stride + (size_t) j] = d_tok;
            ++n_out;
        }
        out.n[i] = n_out;
    }
    cudaEventDestroy(ev);
    if (ok && gf::launch_errors() > 0)
        err = "glm host: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
    cudaSetDevice(dev_);
    return ok;
}

}  // namespace maya::core
