// models/nemochonk/model/nc_state.cpp - the state parts' layout, a call's view of them, and the stand-in
// runtime's arena (nc_state.hpp).  Memory and copies only (nc_dev.hpp): the gpu::fake state test compiles it.
#include "nemochonk/model/nc_state.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace nemochonk::model {

StateLayout make_layout(const loader::Geometry& g, bool f32_kv, bool f32_keys, bool mtp, bool windows,
                        int max_window) {
    StateLayout L;
    L.f32_kv = f32_kv;
    L.f32_keys = f32_keys;
    L.mtp = mtp && g.has_mtp;
    L.windows = windows;
    L.max_window = max_window < 1 ? 1 : max_window;
    L.kv_dim = (int) g.head_dim;
    L.key_dim = (int) g.idx_dim;
    L.gdp_elems = g.gdp_qk_dim * g.gdp_qk_heads * g.gdp_v_dim;
    L.conv_elems = (g.conv_kernel - 1) * g.gdp_channels();
    L.h_dim = g.dim;
    for (const loader::Block& b : g.blocks) {
        if (b.mtp) continue;
        if (b.mixer == 'd') L.attn_blocks.push_back(b.index);
        else L.gdp_blocks.push_back(b.index);
    }
    if (L.mtp)
        for (const loader::Block& b : g.blocks)
            if (b.mtp) L.attn_blocks.push_back(b.index);
    L.n_attn = (int) L.attn_blocks.size();
    L.n_gdp = (int) L.gdp_blocks.size();

    auto add = [&](std::string name, PartKind k, int block, int slot, uint64_t per_cell, uint64_t fixed,
                   sm::Tier t) {
        PartDesc d;
        d.name = std::move(name);
        d.kind = k;
        d.block = block;
        d.slot = slot;
        d.per_cell = per_cell;
        d.fixed = fixed;
        d.tier = t;
        L.parts.push_back(std::move(d));
    };
    for (int a = 0; a < L.n_attn; ++a) {
        const int b = L.attn_blocks[(size_t) a];
        const std::string s = std::to_string(b);
        add("kv." + s, PartKind::kv, b, a, L.kv_row(), 0, sm::Tier::both);
        if (f32_kv) add("kv_v." + s, PartKind::kv_v, b, a, L.kv_row(), 0, sm::Tier::both);
        add("index_keys." + s, PartKind::index_keys, b, a, L.key_row(), 0, sm::Tier::vram);
        if (!f32_keys) add("index_scales." + s, PartKind::index_scales, b, a, 4, 0, sm::Tier::vram);
    }
    for (int i = 0; i < L.n_gdp; ++i) {
        const int b = L.gdp_blocks[(size_t) i];
        const std::string s = std::to_string(b);
        add("gdp." + s, PartKind::gdp, b, i, 0, L.gdp_slot_bytes(), sm::Tier::both);
        if (windows)
            add("gdp_window." + s, PartKind::gdp_window, b, i, 0,
                (uint64_t) (L.max_window + 1) * L.gdp_slot_bytes(), sm::Tier::vram);
    }
    if (L.mtp) add("mtp_h", PartKind::mtp_h, -1, -1, 0, (uint64_t) (L.max_window + 2) * (uint64_t) L.h_dim * 4,
                   sm::Tier::vram);
    add("nc_meta", PartKind::meta, -1, -1, 0, sizeof(Meta), sm::Tier::host);
    return L;
}

sm::Status bind_view(const StateLayout& L, const sm::KvView& kv, ConvView& out, const std::vector<int>* devs) {
    if (kv.parts.size() != L.parts.size())
        return sm::Status::fail("nemochonk: the call carries " + std::to_string(kv.parts.size()) +
                                " state parts, the model declares " + std::to_string(L.parts.size()));
    out.attn.assign((size_t) L.n_attn, AttnSlot{});
    out.gdp.assign((size_t) L.n_gdp, GdpSlot{});
    out.mtp_h = nullptr;
    out.meta = nullptr;
    for (int a = 0; a < L.n_attn; ++a) out.attn[(size_t) a].cells = INT64_MAX;
    for (size_t i = 0; i < L.parts.size(); ++i) {
        const PartDesc& d = L.parts[i];
        const sm::PartView& v = kv.parts[i];
        if (devs && dev::on_device() && i < devs->size() && d.tier != sm::Tier::host) {
            const sm::PartRegion& rv = v.vram;
            if (rv.base && rv.dev != (*devs)[i])
                return sm::Status::fail("nemochonk: part " + d.name + " is on card " + std::to_string(rv.dev) +
                                        ", its block runs on card " + std::to_string((*devs)[i]));
        }
        if (d.per_cell) {
            if (v.split != 0 || v.host.cells != 0)
                return sm::Status::fail("nemochonk: part " + d.name +
                                        " has rows in the host tier - the host tier's streaming is N1.4's, not bound yet");
            if (!v.vram.base || v.vram.cells <= 0 || v.vram.bytes < (uint64_t) v.vram.cells * d.per_cell)
                return sm::Status::fail("nemochonk: part " + d.name + " is missing or smaller than its cells");
            AttnSlot& s = out.attn[(size_t) d.slot];
            s.cells = std::min<int64_t>(s.cells, v.vram.cells);
            if (d.kind == PartKind::kv) s.kv = v.vram.base;
            else if (d.kind == PartKind::kv_v) s.kv_v = v.vram.base;
            else if (d.kind == PartKind::index_keys) s.keys = v.vram.base;
            else s.scales = static_cast<float*>(v.vram.base);
            continue;
        }
        const sm::PartRegion& r = d.tier == sm::Tier::host ? v.host : v.vram;
        if (!r.base || r.bytes < d.fixed)
            return sm::Status::fail("nemochonk: part " + d.name + " is missing or smaller than " +
                                    std::to_string(d.fixed) + " bytes");
        switch (d.kind) {
        case PartKind::gdp:
            out.gdp[(size_t) d.slot].state = static_cast<float*>(r.base);
            out.gdp[(size_t) d.slot].conv = static_cast<float*>(r.base) + L.gdp_elems;
            break;
        case PartKind::gdp_window: out.gdp[(size_t) d.slot].win = static_cast<float*>(r.base); break;
        case PartKind::mtp_h: out.mtp_h = static_cast<float*>(r.base); break;
        case PartKind::meta:
            if (r.dev >= 0) return sm::Status::fail("nemochonk: nc_meta must be host memory");
            out.meta = static_cast<Meta*>(r.base);
            break;
        default: break;
        }
    }
    Meta& m = *out.meta;
    if (m.magic != kMetaMagic) {
        m = Meta{};
        m.magic = kMetaMagic;
        m.format = L.format();
    } else if (m.format != L.format()) {
        return sm::Status::fail("nemochonk: the conversation's parts were written in the other store format");
    }
    return {};
}

void PartArena::alloc(const StateLayout& L, int64_t cells, const std::vector<int>& devs) {
    views_.assign(L.parts.size(), sm::PartView{});
    dev_.clear();
    host_.clear();
    dev_.resize(L.parts.size());
    host_.resize(L.parts.size());
    for (size_t i = 0; i < L.parts.size(); ++i) {
        const PartDesc& d = L.parts[i];
        const uint64_t bytes = d.per_cell ? d.per_cell * (uint64_t) cells : d.fixed;
        sm::PartRegion r;
        r.bytes = bytes;
        r.cells = d.per_cell ? cells : 0;
        if (d.tier == sm::Tier::host) {
            host_[i].assign(bytes, 0);
            r.base = host_[i].data();
            r.dev = -1;
            views_[i].host = r;
        } else {
            const int dv = i < devs.size() ? devs[i] : -1;
            dev::OnDevice on(dev::on_device() ? dv : -1);
            dev_[i] = dev::Buf(bytes);
            r.base = dev_[i].get();
            r.dev = dev::on_device() ? dev::current_device() : -1;
            views_[i].vram = r;
        }
    }
}

std::vector<std::vector<uint8_t>> PartArena::save() const {
    std::vector<std::vector<uint8_t>> out(views_.size());
    for (size_t i = 0; i < views_.size(); ++i) {
        if (!host_[i].empty()) {
            out[i] = host_[i];
        } else {
            out[i].resize(views_[i].vram.bytes);
            if (!out[i].empty()) dev::d2h(out[i].data(), views_[i].vram.base, out[i].size());
        }
    }
    return out;
}

void PartArena::load(const std::vector<std::vector<uint8_t>>& bytes) {
    if (bytes.size() != views_.size()) throw std::runtime_error("PartArena::load: part count differs");
    for (size_t i = 0; i < views_.size(); ++i) {
        if (!host_[i].empty()) {
            if (bytes[i].size() != host_[i].size()) throw std::runtime_error("PartArena::load: a part's size differs");
            host_[i] = bytes[i];
            views_[i].host.base = host_[i].data();
        } else {
            if (bytes[i].size() != views_[i].vram.bytes)
                throw std::runtime_error("PartArena::load: a part's size differs");
            if (!bytes[i].empty()) dev::h2d(views_[i].vram.base, bytes[i].data(), bytes[i].size());
        }
    }
}

size_t PartArena::device_bytes() const {
    size_t n = 0;
    for (const auto& b : dev_) n += b.size();
    return n;
}

}  // namespace nemochonk::model
