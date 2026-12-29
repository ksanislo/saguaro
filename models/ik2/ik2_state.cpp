// models/ik2/ik2_state.cpp - the conversation's parts as the engine's visits (ik2_spec.hpp's layout). No device.
#include "ik2/ik2_model.hpp"

namespace saguaro::model::ik2 {

std::vector<::ik2::host::VisitState> visit_states(const Geometry& g, int tp, int64_t ctx, const KvView& kv, int64_t need,
                                                  std::string& err) {
    std::vector<::ik2::host::VisitState> out;
    const auto& c = g.c;
    const uint64_t KD = (uint64_t) (c.KV / tp) * c.D, C = c.C, row = KD * (uint64_t) kv_value_bytes();
    const int64_t ring = ring_rows(g, ctx);
    auto fail = [&](const std::string& m) {
        err = "ik2: " + m;
        out.clear();
        return out;
    };
    if (kv.parts.size() != (size_t) (tp * kPartsPerMember)) return fail("the conversation does not have this layout's state parts");
    for (int m = 0; m < tp; ++m) {
        const PartView& kg = kv.parts[(size_t) (m * kPartsPerMember)];
        const PartView& kr = kv.parts[(size_t) (m * kPartsPerMember + 1)];
        const PartView& ch = kv.parts[(size_t) (m * kPartsPerMember + 2)];
        const PartView& dr = kv.parts[(size_t) (m * kPartsPerMember + 3)];
        // (ik2-kvstream-144) the K/V window: the family's kv_global is Tier::both (ik2_spec.hpp), the store keeps
        // its newest cells on the card (vram) and its oldest in the host tier (host, [0, split)) - model.hpp's
        // PartView.  The engine's own --kv-streaming never runs on the host path (the load passes it "off"); the
        // window's reads go through the engine's staging pair (ik2_main.cu's stage_visit), which copies the host
        // tier's rows over the bus and the card's rows from the window.  The window is one card's: the spec declares
        // the part Tier::both only under tp == 1, and ik2::host::load refuses a window with a pair.
        if (kg.split != 0 && tp > 1) return fail("the K/V window is one card's, and a pair runs tensor parallel");
        for (const PartView* p : {&kg, &kr, &ch, &dr})
            if (p->vram.dev != m) return fail("a state part of member " + std::to_string(m) + " is not on its card");
        const bool win = kg.split > 0;
        const int64_t fcap = win ? kg.split + kg.vram.cells : (int64_t) kg.vram.cells;
        if (need > fcap || kg.vram.bytes < 2 * (uint64_t) g.n_full * (uint64_t) kg.vram.cells * row)
            return fail("the K/V holds " + std::to_string(fcap) + " positions, " + std::to_string(need) + " needed");
        if (win && (kg.host.cells < kg.split || kg.host.bytes < 2 * (uint64_t) g.n_full * (uint64_t) kg.host.cells * row))
            return fail("the K/V window's host tier is smaller than declared");
        if (kr.vram.bytes < 2 * (uint64_t) g.n_slide * (uint64_t) ring * row || ch.vram.bytes < (uint64_t) c.n_visit * 24 * (KD + C))
            return fail("a fixed state part is smaller than declared");
        if (dr.vram.bytes < draft_rec_bytes(g, tp)) return fail("the verify window's records are smaller than declared");
        uint8_t* full = (uint8_t*) kg.vram.base;
        uint8_t* hfull = win ? (uint8_t*) kg.host.base : nullptr;
        uint8_t* slide = (uint8_t*) kr.vram.base;
        float* hist = (float*) ch.vram.base;
        float* rec = (float*) dr.vram.base;
        int64_t iv = 0;   // the full visits so far (the window's runs are strided by the card's cells, not the cap)
        for (int v = 0; v < c.n_visit; ++v) {
            ::ik2::host::VisitState s;
            if (g.sliding(v)) {
                uint8_t*& at = slide;
                s.cap = (int) ring;
                s.k = at, at += (uint64_t) s.cap * row;
                s.v = at, at += (uint64_t) s.cap * row;
            } else {
                s.cap = (int) fcap;
                if (win) {
                    // position p's run b bytes: the host tier's [0, split) at host.base + (b * host.cells + p) *
                    // row, the card's [split, fcap) at vram.base + (b * vram.cells + p - split) * row (the store's
                    // rule, runtime/conv/tests/store_test.cpp's cell_at).  The engine reads a visit behind one
                    // pointer placed at position 0 (its ring's own convention): the card's pointer sits split rows
                    // before its run, so pointer + q * row is position q for every q - the host tier's rows ride
                    // separately (hk / hv), the engine's stage_visit copies them over the bus.
                    s.k = full + (2 * iv * kg.vram.cells - kg.split) * (int64_t) row;
                    s.v = (uint8_t*) s.k + (uint64_t) kg.vram.cells * row;
                    s.hk = hfull + (2 * iv * kg.host.cells) * (int64_t) row;
                    s.hv = (uint8_t*) s.hk + (uint64_t) kg.host.cells * row;
                } else {
                    uint8_t*& at = full;
                    s.k = at, at += (uint64_t) s.cap * row;
                    s.v = at, at += (uint64_t) s.cap * row;
                }
                ++iv;
            }
            s.split = (int) (g.sliding(v) ? 0 : kg.split);
            s.h_k = hist, hist += 3 * KD;
            s.h_v = hist, hist += 3 * KD;
            s.h_attn = hist, hist += 3 * C;
            s.h_mlp = hist, hist += 3 * C;
            // the verify window's four convs' records (ik2_host.hpp's VisitState): rec_old ([3][C']) then rec_x
            // ([kBlock][C']) a conv, the engine's block path writing and block_rollback reading them
            const uint64_t cc[4] = {KD, KD, C, C};
            for (int i = 0; i < 4; ++i) {
                s.rec_old[i] = rec, rec += kDraftRecOld * cc[i];
                s.rec_x[i] = rec, rec += kDraftRecX * cc[i];
            }
            out.push_back(s);
        }
    }
    return out;
}

}  // namespace saguaro::model::ik2
