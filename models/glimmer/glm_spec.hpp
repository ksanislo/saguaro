// models/glimmer/glm_spec.hpp - the Muse Glimmer family's declaration (ref/ARCH-saguaro.md 3;
// PLAN-glimmer GL1.1): the bridge from the family's OWN declaration - GL0.2's glimmer::loader::ModelSpec,
// which already carries PLAN-glimmer section 3 / section 7's numbers (the per-layer and head bytes, the
// K/V figures in the three formats, the drafter's geometry and state, the caps) - onto the RUNTIME's
// ModelSpec, the seat at include/saguaro/model/model.hpp (ARCH 3: "A model DECLARES everything; the
// runtime plans, allocates, schedules and saves").
//
// Pure: no GPU, no engine, no allocation (ARCH 3's "describe() is pure - from the artifact + the host
// facts"). describe() is total (the DS4 seat's pattern): a pack that will not declare lands the empty
// spec - the family's identity with zeros - and bind() names the error.
//
// The state parts follow the plan's table (section 3) and DRAFT-3 (the drafter's parts ride with the
// conversation):
//   kv_global  the global (NoPE) layers' K/V in the trained INT4-g32 default (Q3; the INT8 figure is the
//              config setting) - vram, then the host tier (kv_host_tier; the tier machinery is GL1.3's)
//   kv_local   the local (SWA) layers' FP16 rings - a fixed 82 MB at 30B, vram
//   drafter_kv the drafter's FP16 rings - fixed, vram (the drafter itself is GL0.7's)
//   drafter_taps the drafter's tap rows - 5 x 6656 FP16 a pending position (DRAFT-3)
// The strided layer sets (13 globals at 3, 7, ..., 51; 39 locals) fold into one part each with the sum
// over the set as its bytes - the DS4 seat's pattern (its kv_source_layers sum the same way,
// ds4_spec.hpp's kv_bytes_per_cell) - with the per-layer arithmetic in the loader, where the golden
// tests hold it.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "glimmer/kernels/glm_store.hpp"
#include "glimmer/loader/gguf_loader.hpp"
#include "maya/kernels/glimmer_attn.hpp"
#include "maya/kernels/glimmer_linear.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::model::glimmer {

// The family's loader + kernels namespaces (the aliases keep the references inside this namespace
// unambiguous - a bare `glimmer::` here would resolve to saguaro::model::glimmer itself).
namespace gl = ::glimmer::loader;
namespace gk = ::glimmer::kernels;

using saguaro::model::Caps;
using saguaro::model::DraftKind;
using saguaro::model::DeterminismClass;
using saguaro::model::LayerRange;
using saguaro::model::ModelSpec;
using saguaro::model::NumaAffinity;
using saguaro::model::ParallelMode;
using saguaro::model::StatePart;
using saguaro::model::StepShape;
using saguaro::model::Tier;
using saguaro::model::VisionSpec;
using saguaro::model::WeightGroup;

// ---- the answer_reserve (D-001: compiled per family; the table's row is the source, never a setting) -------

inline int64_t answer_reserve_cells(std::string_view family) {
    for (const config::FamilyAnswerReserve& row : config::kAnswerReserve)
        if (family == row.family) return row.cells;
    return 32768;   // the table carries no glimmer row yet (GL0.9's tuning pass adds it); the fallback is
                    // the plan's compiled value (PLAN-glimmer section 7: answer_reserve 32,768)
}

// ---- the empty declaration (the total describe()'s refusal shape: the identity, zeros) ----------------------

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = "glimmer";
    s.info.architecture = "muse-glimmer";
    return s;
}

// ---- the per-slot scratch estimate (ARCH 3's ScratchFn: bytes for a StepShape per device) -------------------

// One (row, token) slot's forward workspace, the buffers the model's layer walk holds (glm_model.cpp's
// Impl::Workspace, re-derived here from the geometry): the f32 activations, the q8_1 forms (the quantised
// path's), the split-K partials at the policy's cap, and the per-row view / append staging.  The model's
// own sizing stays the model's until the planner sizes it (the seat's note); this is the declaration's
// honest upper bound - the same figure the DS4 seat carried per slot.
inline uint64_t per_slot_bytes(const gl::Geometry& g) {
    const int64_t E = g.embd, FF = g.ffn;
    const int64_t qdim = g.n_head * g.head_dim, kdim = g.n_kv * g.head_dim;
    const int64_t gqa = g.n_head / g.n_kv;
    // the f32 buffers: x, cur, y, res, pre, down, l_out, h (8 x E); q, gate, attn_out, gated, q_normed
    // (5 x qdim); k, v, k_normed (3 x kdim); up, gt, act (3 x FF)
    const int64_t f32_elems = 8 * E + 5 * qdim + 3 * kdim + 3 * FF;
    uint64_t bytes = (uint64_t) f32_elems * 4;
    // the q8_1 forms: the pre-norm input (xq), the FFN's pre-norm (preq) and act (actq)
    bytes += (uint64_t) maya::kernels::q8_1_row_bytes(E) * 2 + (uint64_t) maya::kernels::q8_1_row_bytes(FF);
    // the split-K partials at the policy's cap (one row's worth; the launch's count rides the longest view)
    bytes += (uint64_t) maya::kernels::glimmer_attn_partials_elems(1, g.n_kv, maya::kernels::kGlmMaxSplits, gqa,
                                                                   g.head_dim) *
             4;
    // the per-row staging: the (row, kv head) views (backend + host) and the append plans
    bytes += (uint64_t) g.n_kv * sizeof(maya::kernels::GlmKvView) * 2 +
             2 * sizeof(gk::GlmAppendPlan);
    return bytes;
}

// ---- describe() (ARCH 3: pure - from the pack, no allocation) ------------------------------------------------

inline ModelSpec describe(const gl::Pack& p) {
    try {
        const gl::Geometry& g = p.geo;
        const gl::Quant uniform = gl::quant_for(p.model.dominant);
        gl::Quant d_uniform;
        const gl::DFlashGeometry* d = nullptr;
        const std::map<std::string, std::string>* d_types = nullptr;
        if (p.has_drafter) {
            d_uniform = gl::quant_for(p.drafter.dominant);
            d = &p.dgeo;
            d_types = &p.drafter.tensor_types;
        }
        // the loader's own declaration (GL0.2): every byte figure, the K/V arithmetic and the drafter's
        // geometry - the numbers the golden tests and glimmer_loader_test hold.
        const gl::ModelSpec ls =
            gl::describe(g, uniform, &p.model.tensor_types, d, d_uniform, d_types);

        ModelSpec s;
        s.info.family = "glimmer";
        s.info.architecture = "muse-glimmer";
        s.info.name = ls.name;
        s.info.trained_context = ls.context;
        s.info.vocab = ls.vocab;
        s.info.layers = ls.layers;

        // the caps (PLAN-glimmer section 7): a read runs beside decode, a read in parts keeps its room,
        // a run of chunks pauses at a layer boundary; the pictures and video ride the external tower
        // (GL1.5 streams it, Q9 - the mmproj's presence in the pack is the family's vision fact); the
        // global K/V has a host tier (GL1.3 fills it); the parallel shapes are the plan's {tp,
        // layer_split, cpu_slice} (the seat's cpu_lane is the cpu_slice's seat name); the drafter is
        // DFlash-2 (the kind is dflash, ARCH 3's DraftKind) when the pack carries one; turbo is empty
        // (Q14: no Turbo until a lossy mode is proposed).
        Caps& c = s.caps;
        c.read_beside = true;
        c.keep_read = true;
        c.layer_pause = true;
        c.images = p.mmproj.present;
        c.kv_host_tier = true;
        c.parallel = {ParallelMode::tp, ParallelMode::layer_split, ParallelMode::cpu_lane};
        if (ls.has_drafter) c.drafts = {DraftKind::dflash};
        c.turbo = {};

        // the weights that must stay (PLAN-glimmer section 7's must: 52 layers x 272.3 MB + head 756 MB;
        // the embedding stays in host RAM, dequantised per token - not a must).  The trunk is the per-layer
        // group; the head is ONE vocab-split tensor, not a per-layer weight, so its group carries the empty
        // range (it claims no layer) with the whole head's bytes - the planner sums the bytes either way.
        {
            WeightGroup trunk;
            trunk.name = "trunk";
            trunk.bytes = (uint64_t) std::max<int64_t>(0, ls.per_layer);
            trunk.quant = p.model.dominant;
            trunk.layers = LayerRange{0, (int) ls.layers};
            s.must.push_back(trunk);
            WeightGroup head;
            head.name = "head";
            head.bytes = (uint64_t) std::max<int64_t>(0, ls.head_bytes);
            head.quant = p.model.dominant;
            head.layers = LayerRange{0, 0};
            s.must.push_back(head);
        }
        // no experts: a dense family (PLAN-glimmer section 7: "experts is empty, so the give-way table
        // has nothing at the expert steps").

        // the conversation's state (PLAN-glimmer section 3's table; DRAFT-3: the drafter's parts with it)
        {
            StatePart kv;
            kv.name = "kv_global";
            kv.tiers = Tier::both;   // vram, then the host tier (Q3's default format is the trained INT4 g32)
            kv.bytes_per_cell = (uint64_t) std::max<int64_t>(0, ls.kv_global_int4);
            kv.fixed_bytes = 0;
            kv.layers = LayerRange{0, (int) ls.layers};
            kv.numa = NumaAffinity{};   // -1: the runtime places it on the node of its device (CTX-3a)
            s.state.push_back(kv);
            StatePart kl;
            kl.name = "kv_local";
            kl.tiers = Tier::vram;      // the fixed rings (window + 16 a layer, FP16)
            kl.bytes_per_cell = 0;
            kl.fixed_bytes = (uint64_t) std::max<int64_t>(0, ls.kv_local_fixed);
            kl.layers = LayerRange{0, (int) ls.layers};
            s.state.push_back(kl);
            if (ls.has_drafter) {
                StatePart dkv;
                dkv.name = "drafter_kv";
                dkv.tiers = Tier::vram;
                dkv.bytes_per_cell = 0;
                dkv.fixed_bytes = (uint64_t) std::max<int64_t>(0, ls.drafter_kv_fixed);
                dkv.layers = LayerRange{0, (int) ls.layers};
                s.state.push_back(dkv);
                StatePart dtaps;
                dtaps.name = "drafter_taps";
                dtaps.tiers = Tier::vram;
                // the tap rows a pending position holds (DRAFT-3: claimed, parked, saved, restored with
                // the conversation) - the loader's per-pending-position figure.
                dtaps.bytes_per_cell = (uint64_t) std::max<int64_t>(0, ls.drafter_taps_bytes);
                dtaps.fixed_bytes = 0;
                dtaps.layers = LayerRange{0, (int) ls.layers};
                s.state.push_back(dtaps);
            }
        }

        // the scratch (ARCH 3's ScratchFn): the per-slot figure times the shape's slots - the model scales
        // its workspace with rows (the width is the bound; a verify window walks it in lockstep calls).
        const uint64_t per_slot = per_slot_bytes(g);
        s.scratch = [per_slot](const StepShape& shape) {
            return (uint64_t) std::max(1, shape.rows) * (uint64_t) std::max(1, shape.width) * per_slot;
        };

        // the vision tower (GL1.5 sizes the peak; Q9: only the activations are a loan, counted during an
        // encode - no reservation).  The tower's max input is 4,096 tokens a picture (the plan's limit).
        if (p.mmproj.present) {
            VisionSpec v;
            v.peak_bytes = 0;   // GL1.5's measurement (PLAN-glimmer section 6's loan estimate)
            v.tokens_per_picture = 4096;
            s.vision = v;
        }

        s.det = DeterminismClass::E1;   // PLAN-glimmer section 7: E1 (MMQ rounding order; the G2 bar, not
                                        // greedy identity - PolyStrata #897)
        s.answer_reserve = answer_reserve_cells("glimmer");
        return s;
    } catch (...) {
        // describe() is total: a pack that will not declare lands the empty spec; bind() names the error.
        return empty_spec();
    }
}

}  // namespace saguaro::model::glimmer