// models/qfn/qfn_arena_host.hpp - a Mac's experts under the model host.  They lie in the window's arena, in the memory
// the chats, macOS and every other program share; the arena gives way for a chat (Model::short_of / give_way) and for macOS's
// pressure, and comes back by the drain's own rules (saguaro/mem/unified_drain.hpp: while answers run, in steps).  Model::take_back
// only books what came back, so that one rule decides over the size.  Everything runs on the host's thread at a moment when
// nothing is on the GPU; post() alone comes from the pressure thread.
#pragma once

#include "card_room.hpp"
#include "saguaro/model/model.hpp"
#include "saguaro/mem/unified_drain.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace saguaro::model::qfn {

class ArenaHost {
public:
    struct Ops {
        std::function<uint64_t(uint64_t)> give, grow;                // the arena's; the bytes
        std::function<uint64_t()> used, given, cap_room;             // what it holds, has given back, may grow by now
        std::function<bool(double& available, double& keep)> room;   // what macOS can give now, and what stays with it
        std::function<double()> pct, now_ms;                         // macOS's available share; a clock
        std::function<int()> level;                                  // 0 normal, 1 warn, 2 critical
        std::function<double()> gpu_at;                              // when the last work on the GPU ended
        std::function<uint64_t()> chats;                             // what the chats (and the rest beside the arena) hold
        std::function<uint64_t(uint64_t)> held;                      // RAM held only to save work later, asked first
        uint64_t phys = 0;
        std::function<void(std::string_view)> log;
    };
    static constexpr double kSeenMs = 2000;   // macOS counts unmapped pages as free about a second late (M2 Max)
    // The least a chat's ask takes, and what then stays the chats' own (the regrow leaves it): a give costs about 85 ms
    // whatever its size (the GPU's buffer over the rest of the arena is made anew), and a new chat asks for its parts one by
    // one - eight asks, 114 MiB, 0.7 s before its first token.  This much holds two chats of about 15K tokens.
    static constexpr uint64_t kGiveLeast = 512ull << 20;

    explicit ArenaHost(Ops ops, bool pressure = true) : o_(std::move(ops)), pressure_(pressure), drain_(drain_ops()) {}
    ArenaHost(const ArenaHost&) = delete;
    ArenaHost& operator=(const ArenaHost&) = delete;

    // What the arena should give before a chat takes `bytes` more, so that macOS keeps its part: at most those bytes, as
    // kv_read_give has it - what macOS lacks beyond them it asks for itself (post), or every short chat empties the arena.
    // Nothing while the chats stay within what they had before: a chat that went left its memory to the next one, and the
    // arena gives when they grow past it (each new chat took its 114 MiB again: 13.5 GB fell to 11.7 in ten chats).
    uint64_t short_of(uint64_t bytes) {
        const uint64_t held = o_.chats(), need = held + bytes;
        base_ = std::min(base_, held);
        if (need <= paid_) return 0;
        const uint64_t most = std::min(bytes, need - paid_);
        need_ = need;
        double avail = 0, keep = 0;
        if (!o_.room(avail, keep)) return 0;
        if (o_.now_ms() - gave_at_ < kSeenMs) avail += (double) gave_;
        return std::min({experts_give((uint64_t) std::max(0.0, avail), bytes, (uint64_t) std::max(0.0, keep)), most, o_.used()});
    }
    // For a chat, kGiveLeast or more; the bytes it gave, all of them.
    uint64_t give_way(uint64_t bytes) {
        const uint64_t got = bytes ? give(std::max(bytes, kGiveLeast)) : 0;
        if (got > 0 && got >= bytes) paid_ = std::max(paid_, need_) + (got - bytes);
        return got;
    }
    // Of what came back since the last call, up to `bytes`.
    uint64_t take_back(uint64_t bytes) {
        const uint64_t n = std::min(bytes, back_);
        back_ -= n;
        return n;
    }

    void post(const saguaro::mem::PressureRequest& r) {
        const std::lock_guard<std::mutex> lk(mu_);
        asks_.push_back(r);
    }
    // macOS's asks as one decision, then the regrow's next look.  `chats`: an idle one's cells may go for the arena.
    void tick(const Model::IdleChats& chats = {}) {
        chats_ = &chats;
        look();
        chats_ = nullptr;
    }
    const saguaro::mem::UnifiedGiveDrain& drain() const { return drain_; }

private:
    uint64_t give(uint64_t bytes) {
        const uint64_t got = o_.give(bytes);
        if (got == 0) return 0;
        const double now = o_.now_ms();
        gave_ = (now - gave_at_ < kSeenMs ? gave_ : 0) + got;
        gave_at_ = now;
        return got;
    }
    uint64_t own() const { return paid_ > base_ ? std::min(paid_ - base_, kGiveLeast) : 0; }   // the chats' part of what is given
    void look() {
        std::vector<saguaro::mem::PressureRequest> asks;
        {
            const std::lock_guard<std::mutex> lk(mu_);
            asks.swap(asks_);
        }
        if (!pressure_) return;
        const double at = o_.gpu_at();
        running_ = at != gpu_at_;
        gpu_at_ = at;
        for (const saguaro::mem::PressureRequest& r : asks)
            if (r.want > 0) paid_ = std::min(paid_, o_.chats());   // (what the chats left is macOS's now)
        if (!asks.empty()) (void) drain_.run_batch(asks);
        (void) drain_.tick(o_.now_ms());
    }
    saguaro::mem::UnifiedGiveDrain::Ops drain_ops() {
        saguaro::mem::UnifiedGiveDrain::Ops d;
        d.give = [this](size_t n) { return (size_t) (n ? give(n) : 0); };   // (a chat asking next counts it too)
        d.regrow = [this](size_t n) {
            const uint64_t g = o_.grow(n);
            back_ += g;
            paid_ = std::max(std::min(paid_, std::max(o_.chats(), base_ + own())), paid_ - std::min(paid_, g));
        };
        d.arena_given = [this] { const uint64_t g = o_.given(); return g - std::min(g, own()); };
        d.cap_room = o_.cap_room, d.pct = o_.pct, d.level = o_.level, d.now_ms = o_.now_ms, d.phys = o_.phys;
        if (o_.held) d.held = [this](size_t n) { return (size_t) o_.held(n); };
        d.running = [this] { return running_; };
        d.idle_kv = [this] { return chats_ && chats_->any && chats_->any(saguaro::mem::kUnifiedKvIdleS); };
        d.kv_yield = [this] { return chats_ && chats_->give ? chats_->give(saguaro::mem::kUnifiedKvIdleS) : (uint64_t) 0; };
        d.log = o_.log;
        return d;
    }

    Ops o_;
    bool pressure_, running_ = false;
    const Model::IdleChats* chats_ = nullptr;   // (while tick() runs)
    double gpu_at_ = 0, gave_at_ = -1e18;
    uint64_t gave_ = 0, back_ = 0;   // given in the last moments; come back and not booked yet
    uint64_t paid_ = 0, need_ = 0;   // the most chats() may be before the arena gives again; what the last ask came to
    uint64_t base_ = ~0ull;          // chats() before the first chat
    std::mutex mu_;
    std::vector<saguaro::mem::PressureRequest> asks_;
    saguaro::mem::UnifiedGiveDrain drain_;
};

}  // namespace saguaro::model::qfn
