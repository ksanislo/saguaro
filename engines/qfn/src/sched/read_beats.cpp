// src/sched/read_beats.cpp - the region's five read-beat statics, moved out of src/sched/read_run.cpp
// (qfn-saves-145 step 2).  The five - adm_multi, br_max, br_fast, br_chunk, br_dec_windows (the declarations
// stay in read_run.hpp, their first-call accessors as the unit-13 stage_room pattern) - carry no checkpoint
// machinery, so the host's one call into this region (models/qfn/qfn_read.cpp's br_dec_windows) now pulls
// THIS object out of strata_sched instead of read_run.o: read_run.o's inline checkpoint wrappers
// (src/conv/checkpoint.hpp's checkpoint_save/restore -> strata::core::conversation_checkpoint_save/restore,
// defined in src/core/conversation_state.cpp) stay engine-side, and with them the host's last wire to the
// engine's session files - the five (conversation_snapshot, conversation_state, conversation_file, session_dir,
// session_log) leave saguaro-model's inputs (cmake/qfn_host_sources.cmake's SAGUARO_QFN_SRC_SESSION) and ride
// strata's SOURCES alone until S10.  The wire was link-time only: the host's one caller of strata::sched::read
// (the checkpoint path's only live caller) is generate.cpp, which the host does not compile.
//
// The bodies are the moved ones, verbatim - the same first-call statics reading the same env reads
// (SAGUARO_SLOT_ADMIT_MULTI, SAGUARO_BATCH_READS_CHUNK, SAGUARO_BATCH_READS_DECODE_WINDOWS), which land here
// under src/ like they did there (the map's C5 rule: the tools suite scans src/ only).  The file joins the GPU
// gate beside read_run.cpp (strata_sched's target_sources on CUDA / HIP, SAGUARO_QFN_SRC_SCHED_GPU on Metal):
// br_max reaches strata::prefill::Prefill, whose header reaches <cuda_runtime.h>.

#include "read_run.hpp"   // the five declarations (strata::sched)

#include "saguaro_qfn/prefill/prefill.hpp"     // strata::prefill::Prefill (batch_reads_max / batch_fast)
#include "saguaro_qfn/program/repeatable.hpp"  // strata::program::repeatable (br_max's bl33 gate)

#include <algorithm>   // std::max (br_chunk / br_dec_windows's clamps)
#include <cstdio>      // std::fprintf / stderr (br_max's two lines)
#include <cstdlib>     // std::getenv / std::atoi (the region's three env reads)
#include <cstdint>     // int64_t (br_fast / br_chunk's return)

namespace strata::sched {

// a run of admissions read beside the slots: the first is `first`, then every one that is next in line; the
// doorbells are served on a thread of their own throughout, the loan is refilled once at the end
// SAGUARO_SLOT_ADMIT_MULTI=1: the admissions' reads go through the prompt path's queue (Prefill::enqueue), one
// job a piece of one chunk into the slot's sessions, so stage 0 reads the next piece (of this admission or the
// next) while the later stages finish this one.  A shorter admission's pieces go to the front of the pieces not
// started yet (at most half of what the one being read has left: as SAGUARO_SLOT_ADMIT's pause, between pieces).
bool adm_multi() {
    static const bool value = [] {
        const char* v = std::getenv("SAGUARO_SLOT_ADMIT_MULTI");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return value;
}

// SAGUARO_BATCH_READS=1 (with SAGUARO_SLOT_ADMIT_MULTI): pending reads share prompt chunks, up to
// SAGUARO_BATCH_READS_MAX (4) of them, each an even share of a chunk (Prefill::take_batch); 0: off.
// SAGUARO_BATCH_READS_CHUNK=N: the reads' loan sized for N-token shared chunks (default: the piece's)
int br_max() {
    static const int value = [] {
        if (strata::program::repeatable()) return 0;   // bl33 --repeatable: no reads beside the slots (DESIGN.md 4.3)
        const int m = strata::prefill::Prefill::batch_reads_max();
        if (m > 0 && !adm_multi()) {
            std::fprintf(stderr, "saguaro batch: SAGUARO_BATCH_READS needs SAGUARO_SLOT_ADMIT_MULTI=1: off\n");
            return 0;
        }
        if (m > 0) {
            const strata::prefill::Prefill::BatchFast f = strata::prefill::Prefill::batch_fast();
            std::fprintf(stderr, "saguaro batch: SAGUARO_BATCH_READS: up to %d reads beside the slots share a prompt "
                                 "chunk; a read of at most %lld tokens goes in the next chunk (FAST; others %lld each)\n",
                         m, (long long) f.tokens, (long long) f.share);
        }
        return m;
    }();
    return value;
}

int64_t br_fast() {
    static const int64_t value = br_max() > 0 ? strata::prefill::Prefill::batch_fast().tokens : 0;
    return value;
}

int64_t br_chunk() {
    static const int64_t value = [] {
        const char* v = std::getenv("SAGUARO_BATCH_READS_CHUNK");
        return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 0;
    }();
    return value;
}

// SAGUARO_BATCH_READS_DECODE_WINDOWS=N (2; 0 off): while slots decode beside the reads, decode TURNS. A turn
// is due when a slot starts decoding, else once the reads ran (1 - SHARE) / SHARE times the last turn
// (SAGUARO_BATCH_READS_DECODE_SHARE, 0.3). Then every stage stops taking queued chunks at its next boundary;
// once no stage reads (a slow stage only delays the start, at most SAGUARO_BATCH_READS_DECODE_DRAIN_MS, 10000),
// the slots decode alone until every decoding group COMPLETED N windows through the last stage (N tokens) and
// the turn lasted SHARE / (1 - SHARE) of the reads before it, at most SAGUARO_BATCH_READS_DECODE_MAX_MS (4000);
// then all stages read again. The pumping thread runs the turns (it never waits); a stage waits between its
// chunks with nothing of the prompt path held, bounded; a chunk with an urgent (FAST) read never waits.
int br_dec_windows() {
    static const int value = [] {
        const char* v = std::getenv("SAGUARO_BATCH_READS_DECODE_WINDOWS");
        return br_max() > 0 ? (v != nullptr ? std::max(0, std::atoi(v)) : 2) : 0;
    }();
    return value;
}

}  // namespace strata::sched