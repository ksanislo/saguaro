// VRAM that gives way to the desktop (SAGUARO_VRAM_GIVEWAY).  Pure policy, no device: the engine samples the card
// about once a second (vram_others.hpp: what every process holds, what the others hold), runs the sample through
// Policy::decide, resizes its expert cache to the target it gets, and tells the policy with applied().
//
// THE RULE.  The card keeps `reserve` bytes free for the desktop (the engine's --vram-reserve-mib, the setup's
// display rule).  When other programs grow into that space the cache gives the difference back AT ONCE, in whole
// segments, never below its floor.  The reserve is the configured one (fix 1: the first-reading rule kept only what
// the start left - 512 MiB on mortar's display card); a shortfall the first reading already shows is the start's own
// (the engine's late allocations, a load sized for a smaller reserve) and is given back as `start_short`, never blamed
// on the other programs - only growth past the first reading's others is `others_grew`.  It takes VRAM back only after the card has had room
// past reserve + margin for `hold` seconds in a row with the others not growing, at most `take_max` a round.  A give
// that comes soon after a take (the other program wanted that VRAM after all) doubles the hold, up to `hold_max`; a
// long quiet stretch halves it again.  No driver on either vendor pushes a signal, hence the sampling.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core::giveway {

inline constexpr int64_t kMiB = int64_t(1) << 20;

struct Config {
    int64_t reserve_b = 3072 * kMiB;        ///< free VRAM kept for the desktop
    int64_t margin_b = 512 * kMiB;          ///< a take-back only maps VRAM free past reserve + margin (hysteresis)
    double hold_s = 45.0;                   ///< room must last this long before a take-back
    double hold_max_s = 600.0;              ///< the hold's ceiling after repeated give/take
    double settle_s = 3.0;                  ///< a give's VRAM may take this long to show in the driver's count
    int64_t take_max_b = 2048 * kMiB;       ///< one take-back round maps at most this much
    int64_t others_jump_b = 256 * kMiB;     ///< the others growing this much between samples restarts the hold
};

/// One look at the card.  `used_b`: every process (this one too); `others_b`: the other processes, -1 unknown.
struct Sample {
    double t_s = 0.0;
    int64_t total_b = -1;
    int64_t used_b = -1;
    int64_t others_b = -1;
};

/// The expert cache: mapped bytes now, its full size, its floor, and the unit it resizes in (a segment).
struct Cache {
    int64_t now_b = 0;
    int64_t max_b = 0;
    int64_t min_b = 0;
    int64_t step_b = 0;
};

enum class Act : int { None = 0, Give = 1, Take = 2 };

enum class Why : int {
    NoReading,   ///< no usable sample: nothing moves
    Steady,      ///< full size, nothing asks
    Full,        ///< full size
    Give,        ///< free VRAM under the reserve: give the shortfall back
    GiveAtMin,   ///< the same, stopped at the floor
    StartShort,  ///< the start itself left less free than the reserve: given back, no other program blamed
    AtMin,       ///< short, but the cache is at its floor already
    Settling,    ///< short, but the last give has not shown in the driver's count yet
    Hold,        ///< room past the margin, waiting out the hold
    NoRoom,      ///< below full size, no room past reserve + margin
    Take,        ///< take VRAM back
};

inline const char* why_name(Why w) {
    switch (w) {
        case Why::NoReading: return "no_reading";
        case Why::Steady: return "steady";
        case Why::Full: return "full";
        case Why::Give: return "others_grew";
        case Why::GiveAtMin: return "others_grew_at_floor";
        case Why::StartShort: return "start_short";
        case Why::AtMin: return "at_floor";
        case Why::Settling: return "settling";
        case Why::Hold: return "holding";
        case Why::NoRoom: return "no_room";
        case Why::Take: return "room_free";
    }
    return "?";
}

struct Decision {
    Act act = Act::None;
    Why why = Why::Steady;
    int64_t target_b = 0;       ///< the cache's size to resize to (Give / Take)
    int64_t free_b = -1;        ///< the card's free VRAM in this sample
    double hold_left_s = 0.0;   ///< Hold: seconds until a take-back may run
};

class Policy {
public:
    explicit Policy(Config c = {}) : c_(c), hold_(c.hold_s) {}

    const Config& config() const { return c_; }
    double hold_now_s() const { return hold_; }
    /// The reserve in force: the configured one, or the first full-size reading's free VRAM when that was less.
    int64_t reserve_now() const { return c_.reserve_b; }
    int64_t gives() const { return gives_; }
    int64_t takes() const { return takes_; }

    /// What the cache should do after this sample.  Updates only what it observes (the calm clock, the others'
    /// baseline, the hold's decay); the bookkeeping of an action is applied()'s, so an action the engine could not
    /// carry out (a loan out, a failed map) changes nothing.
    Decision decide(const Sample& s, const Cache& k) {
        Decision d;
        if (s.total_b <= 0 || s.used_b < 0) {
            d.why = Why::NoReading;
            return d;
        }
        const int64_t step = std::max<int64_t>(1, k.step_b);
        const int64_t free_b = std::max<int64_t>(0, s.total_b - s.used_b);
        d.free_b = free_b;
        if (hold_ > c_.hold_s && last_give_t_ >= 0.0 && s.t_s - last_give_t_ > 4.0 * hold_)
            hold_ = std::max(c_.hold_s, hold_ / 2.0);   // a long quiet stretch: back toward the base hold
        if (s.others_b >= 0) {
            if (last_others_ >= 0 && s.others_b - last_others_ >= c_.others_jump_b) calm_since_ = -1.0;
            last_others_ = s.others_b;
        }
        const int64_t reserve = reserve_now();
        if (!seen_) {   // the first reading: the others it shows are the baseline, a shortfall then is the start's
            seen_ = true;
            base_others_ = s.others_b;
            start_short_ = reserve > free_b;
        }
        // others' growth since the first reading decides the blame (unknown others: a shortfall after a give is theirs)
        const bool others_grew = s.others_b >= 0 && base_others_ >= 0 ? s.others_b - base_others_ >= c_.others_jump_b
                                                                       : !start_short_ || gives_ > 0;
        int64_t short_b = reserve - free_b;
        if (short_b > 0) {
            calm_since_ = -1.0;
            if (last_give_t_ >= 0.0 && s.t_s - last_give_t_ < c_.settle_s) {
                short_b -= last_give_b_;   // (that much is on its way to the driver's count)
                if (short_b <= 0) {
                    d.why = Why::Settling;
                    return d;
                }
            }
            if (k.now_b <= k.min_b) {
                d.why = Why::AtMin;
                return d;
            }
            const int64_t give = (short_b + step - 1) / step * step;
            d.act = Act::Give;
            d.target_b = std::max(k.min_b, k.now_b - give);
            d.why = !others_grew && start_short_ ? Why::StartShort
                  : k.now_b - give < k.min_b ? Why::GiveAtMin : Why::Give;
            return d;
        }
        if (k.now_b >= k.max_b) {
            calm_since_ = -1.0;
            d.why = gives_ == 0 ? Why::Steady : Why::Full;
            return d;
        }
        const int64_t room = free_b - reserve - c_.margin_b;
        const int64_t gap = k.max_b - k.now_b;
        if (room < std::min(step, gap)) {
            calm_since_ = -1.0;
            d.why = Why::NoRoom;
            return d;
        }
        if (calm_since_ < 0.0) calm_since_ = s.t_s;
        if (s.t_s - calm_since_ < hold_) {
            d.why = Why::Hold;
            d.hold_left_s = hold_ - (s.t_s - calm_since_);
            return d;
        }
        int64_t take = std::min({room, std::max(c_.take_max_b, step), gap});
        if (take < gap) take = take / step * step;   // whole segments, except the last (shorter) one
        if (take <= 0) {
            d.why = Why::NoRoom;
            return d;
        }
        d.act = Act::Take;
        d.why = Why::Take;
        d.target_b = k.now_b + take;
        return d;
    }

    /// The engine carried `d` out at `t_s`; the cache went from `before_b` to `now_b` bytes.
    void applied(const Decision& d, double t_s, int64_t before_b, int64_t now_b) {
        if (d.act == Act::Give && now_b < before_b) {
            ++gives_;
            if (last_take_t_ >= 0.0 && t_s - last_take_t_ < 2.0 * hold_) hold_ = std::min(c_.hold_max_s, hold_ * 2.0);
            last_give_t_ = t_s;
            last_give_b_ = before_b - now_b;
            calm_since_ = -1.0;
        } else if (d.act == Act::Take && now_b > before_b) {
            ++takes_;
            last_take_t_ = t_s;   // (the calm clock keeps running: the next round may take more at once)
        }
    }

private:
    Config c_;
    double hold_;
    bool seen_ = false, start_short_ = false;
    int64_t base_others_ = -1;   // (the first reading's others)
    double calm_since_ = -1.0;
    double last_give_t_ = -1.0;
    double last_take_t_ = -1.0;
    int64_t last_give_b_ = 0;
    int64_t last_others_ = -1;
    int64_t gives_ = 0;
    int64_t takes_ = 0;
};

}  // namespace strata::core::giveway

// the top-level tree's engines (GLM, ...) name it under their own namespace (include/maya/core/vram_giveway.hpp)
namespace maya::core {
namespace giveway = ::strata::core::giveway;
}
