// models/glimmer/register.cpp - the Muse Glimmer family's registration (ARCH 3: "models/<family>/
// register.cpp"; PLAN-glimmer GL1.1): the family's describe() and factory in the registry.  No engine
// path calls the registry yet (the engine binary and the placement are GL1.2's).
#include "saguaro/model/model.hpp"

#include "glm_model.hpp"
#include "glm_spec.hpp"

namespace saguaro::model::glimmer {

// describe() is total (ARCH 3: pure, no failure path of its own): a pack that will not load declares
// the family's shape with zeros (the empty spec); bind() names the error.
ModelSpec describe_config(const ModelConfig& cfg) {
    try {
        const ::glimmer::loader::Pack p = ::glimmer::loader::load_pack(cfg.pack, "", "");
        ModelSpec s = describe(p);
        if (!cfg.drafter && s.state.size() > (size_t) kPartDrafter) {
            s.caps.drafts.clear();
            s.state.resize((size_t) kPartDrafter);
        }
        return s;
    } catch (...) {
        return empty_spec();
    }
}

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<GlimmerModel>(cfg); }

// The registration, called once per binary (the engine's start, or a test).  An explicit call rather
// than a static registrar: a static object in an archive member nothing references is never linked.
void register_glimmer() { register_family("glimmer", &describe_config, &make_model); }

}  // namespace saguaro::model::glimmer
