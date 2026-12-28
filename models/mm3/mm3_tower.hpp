// models/mm3/mm3_tower.hpp - MiniMax-M3.1's tower behind the runtime's vision seat (mm3-pictures-144, unit 4).
//
// The host's picture step (runtime/sched's HostLoop) encodes a request's IMG1 blob with the family's
// vision::Tower and splices the SVE1 answer's rows into every read (host-pictures-141 step 1).  This is
// MiniMax's seat adapter over the ENGINE'S OWN tower (src/mm3's ::mm3::Vision, loaded by the engine the
// family's Model holds): the pack's tower needs no mmproj file beside the pack, and the weights stay where
// the engine's load put them (host memory, the pack's mapping).  NemoChonk's tower is the other in-host
// kind (models/nemochonk/model/nc_vision.hpp: the mmproj file read by the family); Glimmer's is external
// (models/glimmer/vision's GlimmerTower); this is the first whose tower is the pack's own.
//
// Q9 (ref/DECISIONS-ken-glimmer.md): nothing is resident between pictures - an encode takes the device
// room it needs and gives it back (the engine's own rule): the lender's (the experts' staging slots,
// Vision::set_lender) beside what the loop lent (pic_place's card_lend of the plan's loan), and the room is
// the engine's figure (Vision::room_bytes, mm3_vision.hpp's vision_room_max for the plan - the same code).
// The engine's tower has no CPU path: a picture the room will not hold is refused, and that request alone
// ends (place()'s answer says so).
#pragma once

#include "saguaro/model/model.hpp"

#include <atomic>
#include <string>

namespace mm3 {
class Vision;   // the engine's tower (src/mm3/mm3_vision.hpp - a pure header; this file never includes it)
}

namespace saguaro::model::mm3 {

/// The family's seat adapter.  The engine's tower outlives it (Mm3Model holds the engine and the tower; the
/// engine is destroyed after the tower's owner goes).  Nothing is owned or started here.
class Mm3Tower : public saguaro::model::vision::Tower {
public:
    explicit Mm3Tower(::mm3::Vision* vis) : vis_(vis) {}

    // The activation loan at the tower's maximum input (D-031): the device memory one encode of the largest
    // picture the tower reads takes - the engine's own figure (Vision::room_bytes).  Q9: only the activations
    // are a loan; the weights stay in RAM and are not counted.
    uint64_t peak_bytes() const override;

    // The rows the largest picture the tower reads carries: the engine's rule (Vision::tokens: sides
    // multiples of the factor, at most max_pixels pixels) - max_pixels / factor^2, 576 for the released
    // geometry.  The server scales every picture to the tower's maximum before encoding (the seat's contract).
    int tokens_per_picture() const override;

    // One encode: the IMG1 blob's pictures in prompt order -> one SVE1 file, one record per picture (the
    // host's sve1_read reads it back).  False + err: the blob is not IMG1 or the engine's tower refused a
    // picture; the partial file is removed.  `abandon` is checked before the file is opened and before
    // every picture: an abandoned encode writes no usable file.
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;

    // The encodes run on the engine's card (Vision::device()); the engine's tower has no CPU path, so a
    // card encode that failed runs again at the same card (run_tower's CPU retry cannot help it).
    bool on_gpu() const override;

    // The card the encodes run on, as this process numbers it (the engine's vision_gpu - the plan's first
    // card).  -1 without the engine's tower.
    int device() const override;

    // R1's order, as this tower has it: the encode runs on the engine's card - its room is the engine's
    // lender's (the experts' staging slots) beside what the loop lent (pic_place's card_lend of the loan
    // above) - and there is no CPU path: a picture the room will not hold is refused, and that request
    // alone ends.  No park: the loan is not the chats' K/V's, and the lender's room is the engine's to give.
    saguaro::model::vision::PlacePlan place(const saguaro::model::vision::PlaceFacts& f) const override;

private:
    ::mm3::Vision* vis_;   // the engine's tower (not owned; the engine outlives the tower)
};

}  // namespace saguaro::model::mm3