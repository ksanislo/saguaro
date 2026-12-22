// app/model_host/host_main.cpp - `saguaro-model` (host_main.hpp has the usage).
#include "host_main.hpp"

#include "maya/artifact/gguf_reader.hpp"
#include "maya/platform/protocol_out.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro/model/model.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "saguaro/serve/engine_server.hpp"
#include "stop_signals.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifndef MAYA_VERSION
#define MAYA_VERSION "0"
#endif

namespace saguaro::app {

namespace sm = saguaro::model;

namespace {

// A pack's general.architecture -> the family that serves it (the families' own spec headers name both).
struct ArchFamily {
    const char* arch;
    const char* family;
};
constexpr ArchFamily kArchFamily[] = {{"nemochonk", "nemochonk"}, {"muse-glimmer", "glimmer"}};

struct Args {
    std::string family, pack, session_dir, mode = "serve";
    std::vector<int> devices{0};
    int parallel = 2, chunk = 512, draft = 0, resident = 4, keep = 64;
    int64_t max_context = 0, cells = 0;
    int turn_token = -1;
    double save_delay = 120;
};

std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ','))
        if (!x.empty()) v.push_back(std::atoi(x.c_str()));
    return v;
}

int usage() {
    std::fprintf(stderr,
                 "usage: saguaro-model --pack <gguf> [--family <name>] [--devices 0] [--parallel N] "
                 "[--max-context N] [--chunk N] [--draft D] [--cells N] [--session-dir D] [--resident N] "
                 "[--keep N] [--describe | --plan | --serve]\n");
    return 2;
}

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "saguaro-model: %s needs a value\n", k.c_str());
                std::exit(usage());
            }
            return argv[++i];
        };
        if (k == "--family") a.family = next();
        else if (k == "--pack") a.pack = next();
        else if (k == "--devices") a.devices = ints(next());
        else if (k == "--parallel") a.parallel = std::atoi(next().c_str());
        else if (k == "--max-context") a.max_context = std::atoll(next().c_str());
        else if (k == "--chunk") a.chunk = std::atoi(next().c_str());
        else if (k == "--draft") a.draft = std::atoi(next().c_str());
        else if (k == "--turn-token") a.turn_token = std::atoi(next().c_str());
        else if (k == "--save-delay") a.save_delay = std::atof(next().c_str());
        else if (k == "--cells") a.cells = std::atoll(next().c_str());
        else if (k == "--session-dir") a.session_dir = next();
        else if (k == "--resident") a.resident = std::atoi(next().c_str());
        else if (k == "--keep") a.keep = std::atoi(next().c_str());
        else if (k == "--describe") a.mode = "describe";
        else if (k == "--plan") a.mode = "plan";
        else if (k == "--serve") a.mode = "serve";
        else if (k == "-h" || k == "--help") return false;
        else {
            std::fprintf(stderr, "saguaro-model: unknown argument %s\n", k.c_str());
            return false;
        }
    }
    return !a.pack.empty();
}

std::string family_of(const Args& a, std::string& err) {
    if (!a.family.empty()) return a.family;
    try {
        maya::GgufFile g(a.pack);
        const maya::MetaValue* v = g.get("general.architecture");
        if (!v) {
            err = a.pack + " carries no general.architecture - name the family with --family";
            return "";
        }
        for (const ArchFamily& af : kArchFamily)
            if (v->s == af.arch) return af.family;
        err = "no registered family serves architecture '" + v->s + "' - name one with --family";
    } catch (const std::exception& e) {
        err = std::string("reading ") + a.pack + ": " + e.what();
    }
    return "";
}

const char* tier_name(sm::Tier t) { return t == sm::Tier::vram ? "vram" : t == sm::Tier::host ? "host" : "both"; }

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += c;
        else if ((unsigned char) c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
            o += b;
        } else o += c;
    }
    return o + "\"";
}

std::string spec_json(const sm::ModelSpec& s) {
    std::ostringstream o;
    o << "{\"family\": " << jstr(s.info.family) << ", \"architecture\": " << jstr(s.info.architecture)
      << ", \"name\": " << jstr(s.info.name) << ", \"trained_context\": " << s.info.trained_context
      << ", \"vocab\": " << s.info.vocab << ", \"layers\": " << s.info.layers
      << ", \"answer_reserve\": " << s.answer_reserve << ", \"det\": \""
      << (s.det == sm::DeterminismClass::E0 ? "E0" : "E1") << "\", \"caps\": {\"read_beside\": "
      << (s.caps.read_beside ? "true" : "false") << ", \"kv_host_tier\": " << (s.caps.kv_host_tier ? "true" : "false")
      << ", \"images\": " << (s.caps.images ? "true" : "false") << ", \"drafts\": " << s.caps.drafts.size()
      << "}, \"must\": [";
    for (size_t i = 0; i < s.must.size(); ++i)
        o << (i ? ", " : "") << "{\"name\": " << jstr(s.must[i].name) << ", \"bytes\": " << s.must[i].bytes
          << ", \"quant\": " << jstr(s.must[i].quant) << ", \"layers\": [" << s.must[i].layers.begin << ", "
          << s.must[i].layers.end << "]}";
    o << "], \"experts\": [";
    for (size_t i = 0; i < s.experts.size(); ++i)
        o << (i ? ", " : "") << "{\"layers\": [" << s.experts[i].layers.begin << ", " << s.experts[i].layers.end
          << "], \"n\": " << s.experts[i].n << ", \"bytes_per_expert\": " << s.experts[i].bytes_per_expert
          << ", \"quant\": " << jstr(s.experts[i].quant) << "}";
    o << "], \"state\": [";
    for (size_t i = 0; i < s.state.size(); ++i)
        o << (i ? ", " : "") << "{\"name\": " << jstr(s.state[i].name) << ", \"tiers\": \""
          << tier_name(s.state[i].tiers) << "\", \"bytes_per_cell\": " << s.state[i].bytes_per_cell
          << ", \"fixed_bytes\": " << s.state[i].fixed_bytes << ", \"layers\": [" << s.state[i].layers.begin
          << ", " << s.state[i].layers.end << "]}";
    o << "]}";
    return o.str();
}

// The spec as the planner's demand: the must weights, the experts, the per-cell parts as K/V bytes per token,
// the fixed parts and the step's scratch as the per-device overhead.
mem::ModelDemand demand_of(const sm::ModelSpec& s, int rows, int width) {
    mem::ModelDemand d;
    for (const sm::WeightGroup& w : s.must) d.weights_must_bytes += w.bytes;
    for (const sm::ExpertGroup& e : s.experts) d.expert_bytes += (uint64_t) e.n * e.bytes_per_expert;
    uint64_t fixed = 0;
    for (const sm::StatePart& p : s.state) {
        d.kv_bytes_per_token += p.bytes_per_cell;
        fixed += p.fixed_bytes;
    }
    d.overhead_device_bytes = fixed * (uint64_t) rows +
                              (uint64_t) rows * (uint64_t) width * (uint64_t) std::max<int64_t>(1, s.info.vocab) * 4;
    if (s.scratch) d.overhead_device_bytes += s.scratch(sm::StepShape{rows, width});
    return d;
}

mem::MachineFacts facts_of(const std::vector<int>& devs, mem::PartMemory& memory) {
    mem::MachineFacts f;
    for (int d : devs) {
        size_t fr = 0, tot = 0;
        memory.mem_info(d, &fr, &tot);
        mem::DeviceFact df;
        df.vram_bytes = tot;
        f.devices.push_back(df);
    }
    f.ram_bytes = (uint64_t) sysconf(_SC_PHYS_PAGES) * (uint64_t) sysconf(_SC_PAGE_SIZE);
    return f;
}

wire::Value vint(int64_t i) {
    wire::Value v;
    v.t = wire::Value::T::Int;
    v.i = i;
    return v;
}
wire::Value vstr(const std::string& s) {
    wire::Value v;
    v.t = wire::Value::T::Str;
    v.s = s;
    return v;
}

}  // namespace

int host_main(int argc, char** argv, MemoryFactory memory_factory) {
    Args a;
    if (!parse(argc, argv, a)) return usage();
    if (a.mode == "serve") maya::platform::protocol_init();   // fd 1 for the frames only, before any thread
    if (a.mode == "serve") block_stop_signals();   // (before any thread: the watcher alone takes them)
    std::string err;
    const std::string fam_name = family_of(a, err);
    const sm::Family* fam = fam_name.empty() ? nullptr : sm::find_family(fam_name);
    if (!fam && err.empty()) {
        err = "no family '" + fam_name + "' is registered (registered:";
        for (const std::string& n : sm::family_names()) err += " " + n;
        err += ")";
    }
    std::unique_ptr<mem::PartMemory> memory = memory_factory();
    sm::ModelConfig cfg;
    cfg.pack = a.pack;
    cfg.max_context = a.max_context;
    cfg.devices = a.devices;
    cfg.parallel = a.parallel;
    cfg.drafter = true;   // the drafter's parts are in the layout either way (DRAFT-3); --draft 0 offers none
    cfg.vision = false;

    if (a.mode != "serve") {
        if (!fam) {
            std::fprintf(stderr, "saguaro-model: %s\n", err.c_str());
            return 1;
        }
        const sm::ModelSpec spec = fam->describe(cfg);
        std::string out;
        if (a.mode == "describe") {
            out = spec_json(spec) + "\n";
        } else {
            mem::PlanConfig pc;
            pc.max_context = (uint64_t) (a.max_context > 0 ? a.max_context : spec.info.trained_context);
            pc.parallel = (uint64_t) a.parallel;
            out = mem::to_json(mem::plan(facts_of(a.devices, *memory), demand_of(spec, a.parallel, 1 + a.draft), pc)) + "\n";
        }
        std::fwrite(out.data(), 1, out.size(), stdout);
        return 0;
    }

    // ---- the wire 3 session
    serve::FrameIO io(0, maya::platform::protocol_fd());
    serve::EngineServer es(io);
    wire::Kv caps;
    caps["batch"] = vint(1);
    caps["host"] = vstr("saguaro-model");
    wire::Kv settings;
    if (!es.handshake(fam ? fam_name : std::string("none"), MAYA_VERSION, "saguaro-model", caps, settings, err)) {
        std::fprintf(stderr, "[host] %s\n", err.c_str());
        return 1;
    }
    if (!fam) {
        es.fatal(err);
        return 1;
    }
    if (a.devices.size() != 1) {
        // the parts' devices come from the family's placement, which the interface does not report yet
        es.fatal("the model host serves one device today (--devices names " + std::to_string(a.devices.size()) + ")");
        return 1;
    }
    const sm::ModelSpec spec = fam->describe(cfg);
    const int64_t ctx = a.max_context > 0 ? a.max_context : spec.info.trained_context;
    std::fprintf(stderr, "[host] %s (%s): vocab %lld, context %lld, %zu state parts, %d rows, draft %d\n",
                 fam_name.c_str(), spec.info.name.c_str(), (long long) spec.info.vocab, (long long) ctx,
                 spec.state.size(), a.parallel, a.draft);
    std::unique_ptr<sm::Model> model = fam->factory(cfg);
    if (!model) {
        es.fatal("the family's factory built no model");
        return 1;
    }
    const int dev = a.devices[0];
    // one device: the family's own one-card placement on cfg.devices[0] (bind's exec plan stays null; exec::choose
    // over several cards waits for the parts' devices to come back from the family - follow-up)
    const mem::PlanResult mp =
        mem::plan(facts_of(a.devices, *memory), demand_of(spec, a.parallel, 1 + a.draft),
                  mem::PlanConfig{(uint64_t) ctx, (uint64_t) a.parallel});
    if (!mp.valid)
        std::fprintf(stderr, "[host] the memory plan is short (%s) - loading anyway, the family binds its own weights\n",
                     mp.largest_term.c_str());
    const sm::Status bs = model->bind(sm::Model::BindInput{&mp, nullptr});
    if (!bs.ok) {
        es.fatal("bind: " + bs.message);
        return 1;
    }
    conv::StoreConfig sc;
    sc.initial_cells = a.cells > 0 ? a.cells : std::min<int64_t>(ctx, 4096);
    sc.max_cells = ctx;
    sc.resident = a.resident;
    sc.keep = a.keep;
    sc.dir = a.session_dir;
    sc.identity = conv::spec_identity(spec, a.pack);
    for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : dev);
    conv::Store store(spec, *memory, sc);
    const int found = store.load_dir();
    if (found) std::fprintf(stderr, "[host] %d saved conversations in %s\n", found, a.session_dir.c_str());
    sched::HostConfig hc;
    hc.rows = a.parallel;
    hc.turn_token = a.turn_token;
    hc.save_delay_s = a.save_delay;
    hc.max_draft = a.draft;
    hc.chunk = a.chunk;
    hc.head_dev = memory->device_backed() ? dev : -1;
    sched::HostLoop loop(*model, spec, store, *memory, hc, es);
    if (!loop.ready()) {
        es.fatal("no memory for the logits window (" + std::to_string(a.parallel) + " rows x " +
                 std::to_string(1 + a.draft) + " cells x " + std::to_string(spec.info.vocab) + " floats) after the load");
        return 1;
    }
    // a service stop: the rows end, the exit save runs (the gate: no quit() once the loop is gone)
    auto gate = std::make_shared<std::pair<std::mutex, sched::HostLoop*>>();
    gate->second = &loop;
    on_stop_signal([gate] {
        std::lock_guard lk(gate->first);
        if (gate->second) gate->second->quit();
    });
    wire::Kv info;
    info["family"] = vstr(fam_name);
    info["model"] = vstr(spec.info.name);
    info["vocab"] = vint(spec.info.vocab);
    info["multi"] = vint(a.parallel);
    info["max_context"] = vint(ctx);
    info["draft"] = vint(model->drafter() ? std::min(a.draft, model->drafter()->max_drafts()) : 0);
    info["memory"] = vstr(memory->name());
    es.info(info);
    es.ready(ctx);
    const std::string why = es.serve(loop);
    {
        std::lock_guard lk(gate->first);
        gate->second = nullptr;
    }
    store.save_all();
    const sched::LoopStats& ls = loop.stats();
    const conv::StoreStats& ss = store.stats();
    std::fprintf(stderr,
                 "[host] ended (%s): %llu steps (%llu row-steps, at most %d rows), %llu tokens, drafts %llu / %llu, "
                 "reads %llu tokens; conversations: %llu parked, %llu restored, %llu saved, %llu loaded, %llu dropped\n",
                 why.c_str(), (unsigned long long) ls.steps, (unsigned long long) ls.step_rows, ls.max_rows_seen,
                 (unsigned long long) ls.tokens, (unsigned long long) ls.drafts_accepted,
                 (unsigned long long) ls.drafts_offered, (unsigned long long) ls.prefill_tokens,
                 (unsigned long long) ss.parks, (unsigned long long) ss.restores, (unsigned long long) ss.saves,
                 (unsigned long long) ss.loads, (unsigned long long) ss.drops);
    return 0;
}

}  // namespace saguaro::app
