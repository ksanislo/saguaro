// models/hy4/hy4_tower.hpp - Hy4-Flash's seat adapter over the engine's own vision tower (hy4-pictures-144, unit 7).
//
// The host's picture step (runtime/sched's HostLoop) encodes a request's IMG1 blob with the family's
// vision::Tower and splices the SVE1 answer's rows into every read (host-pictures-141 step 1).  This is Hy4's
// seat adapter over the ENGINE'S OWN tower (src/hy4's ::hy4::Vision, loaded by the engine the family's bind()
// holds): the pack carries the tower (hy4.txt's vision.* keys and the mmproj file's tensors), so no mmproj file
// stands beside the pack and the weights stay where the engine's load put them (host memory, the pack's
// mapping).  NemoChonk's tower is the other in-host kind (models/nemochonk/model/nc_vision.hpp: the mmproj file
// read by the family); mm3's is the same kind as this one (models/mm3/mm3_tower.hpp: the pack's own tower, the
// engine's ::mm3::Vision behind the seat); this is Hy4's.
//
// Q9 (ref/DECISIONS-ken-glimmer.md): nothing is resident between pictures - the engine's tower keeps nothing in
// its memory between encodes (src/hy4/hy4_vision.hpp's load: "an encode takes the room it needs and gives the
// room back"), copying the weights to the card a stage at a time.  The room is the engine's own: lent by the head
// GPU's prompt buffers while a picture is read (Vision's vis_lend) or allocated and freed by the encode itself
// (vis_own); the host's plan books the loan (the family's describe(): VisionSpec::peak_bytes = vision_room_max,
// hy4_vision.hpp's figure) and the loop lends it (pic_place's card_lend).  The engine's tower has no CPU path: a
// picture the room will not hold is refused, and that request alone ends (place()'s answer says so).
//
// The seat's answers come from the engine's Model through TowerEngine below - the family's bind() fills them from
// the loaded ::hy4::Model (Model::encode_image / vision / vision_room_bytes), and a test fills them with a fake:
// the seat's file logic (the IMG1 read, the per-picture encode, the SVE1 answer, the abandon checks) is the same
// either way, so it is testable without a card (the plan's "tests on the fake card").  mm3's seat holds the
// engine's ::mm3::Vision directly; Hy4's tower lives behind the engine's Model, whose methods are not virtual, so
// the seam is how this seat stays testable on CPU - the one departure from mm3's shape, and why.
#pragma once

#include "saguaro/model/model.hpp"

#include "hy4_vision.hpp"   // (::hy4::VisionGeo's definition - a pure header, no GPU include)

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace saguaro::model::hy4fam {

/// The engine's tower's answers the seat needs.  The family's bind() fills them from the loaded ::hy4::Model; a
/// test fills them with a fake (the seat's file logic is the same).  `geo` null: no tower loaded (the family does
/// not seat one - the placement's note says why).
struct TowerEngine {
    // one picture's rows: rgb (height x width x 3) -> rows F32 [tokens][out_dim] - the engine's
    // Model::encode_image (it checks the rows against the tower's rule and refuses a picture it does not read)
    std::function<bool(const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err)> encode;
    const ::hy4::VisionGeo* geo = nullptr;   // the tower's geometry (Model::vision; stable for the engine's life)
    uint64_t room_bytes = 0;                 // the device memory an encode of the largest picture takes (the engine's figure)
    int device = -1;                         // the card the encodes run on (the head GPU the engine loaded the tower on)
};

/// The family's seat adapter.  The engine's tower outlives it (the family's bind() loads the engine and the seat
/// together; the engine is destroyed after the seat's owner goes).  Nothing is owned or started here.
class Hy4Tower final : public saguaro::model::vision::Tower {
public:
    explicit Hy4Tower(TowerEngine e) : e_(std::move(e)) {}

    // The activation loan at the tower's maximum input (D-031): the device memory one encode of the largest
    // picture the tower reads takes - the engine's own figure (Model::vision_room_bytes, Vision::room_for's).  Q9:
    // only the activations are a loan; the weights stay in RAM (the pack's mapping) and are not counted.
    uint64_t peak_bytes() const override { return e_.room_bytes; }

    // The rows the largest picture the tower reads carries (hy4_vision.hpp's vision_tokens_per_picture: the worst
    // case of VisionGeo::tokens' rule, the room sized against).  1 without a tower (the family does not seat one).
    int tokens_per_picture() const override;

    // One encode: the IMG1 blob's pictures in prompt order -> one SVE1 file, one record per picture (the host's
    // sve1_read reads it back).  False + err: the blob is not IMG1 or the engine's tower refused a picture; the
    // partial file is removed.  `abandon` is checked before the file is opened and before every picture: an
    // abandoned encode writes no usable file.
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;

    // The encodes run on the engine's card (the head GPU it loaded the tower on); the engine's tower has no CPU
    // path, so a card encode that failed runs again at the same card (run_tower's CPU retry cannot help it).
    bool on_gpu() const override { return e_.geo != nullptr && e_.device >= 0; }

    // The card the encodes run on, as this process numbers it (the head GPU the engine loaded the tower on).
    // -1 without one.
    int device() const override { return e_.device; }

    // R1's order, as this tower has it: the encode runs on the engine's card - its room is the head GPU's prompt
    // buffers (idle while a picture is read) beside what the loop lent (pic_place's card_lend of the loan above) -
    // and there is no CPU path: a picture the room will not hold is refused, and that request alone ends.  No
    // park: the loan is not the chats' K/V's, and the room is the engine's to give.
    saguaro::model::vision::PlacePlan place(const saguaro::model::vision::PlaceFacts& f) const override;

private:
    TowerEngine e_;   // the engine's tower's answers (not owned; the engine outlives the seat)
};

}  // namespace saguaro::model::hy4fam