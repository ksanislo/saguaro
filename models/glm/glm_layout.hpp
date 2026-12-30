// models/glm/glm_layout.hpp - the cost-model layout search of the GLM layer split (glm_auto_bounds,
// host_read_bps, glm_search_bounds), moved out of src/core/glm_model.cu to sit beside the host's
// place() (glm_pack.hpp) - glm-dead-145 A4, the map's "split search from the pack alone" seat.
// A FRAGMENT, not a self-contained header: glm_model.cu includes it at the site these functions used
// to live, and it prices a miss with that file's own pack helpers - Exl3Table, exl3_table,
// pack_row_vram, kMtpRaw/kMtpB16/kMtpF32, mtp_dense_vram - defined above the include, plus the
// translation unit's includes (glm_fast_state.hpp's glmfast::, glm_model.hpp's Glm5Geometry/Glm5Model,
// the CUDA/HIP runtime) and its namespaces.  Nothing else includes it: until the load machinery moves
// here too (D3), the search runs in the engine's translation unit, with its static linkage and its
// results as they were.

#pragma once

// "auto" across more than two devices: each later part starts where the layers before it - weighed by their
// experts' bytes (native_experts.txt) plus an even share of the dense weights - reach the devices before it's share
// of the free VRAM, so each device's expert pool holds about the same fraction of its own layers' experts
static std::vector<int> glm_auto_bounds(const std::string& pack_dir, int n_layers, const std::vector<int>& devs) {
    std::vector<double> cost((size_t) n_layers, 0.2e9);   // ~8.6 GB of dense weights over 45 layers
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        double n_expert = 0;
        while (std::getline(ne, line)) {
            if (line.rfind("#", 0) == 0) {
                const size_t k = line.find("n_expert ");
                if (k != std::string::npos) n_expert = std::atof(line.c_str() + k + 9);
                continue;
            }
            std::istringstream ss(line);
            long long layer = -1, gu = 0, dt = 0, off = 0, blob = 0;
            if (ss >> layer >> gu >> dt >> off >> blob && layer >= 0 && layer < n_layers)
                cost[(size_t) layer] += (double) blob * n_expert;
        }
        Exl3Table xt;   // an EXL3 pack keeps its experts in exl3.txt
        std::string xe;
        if (exl3_table(pack_dir, xt, xe))
            for (const auto& kv : xt.layers)
                if (kv.first >= 0 && kv.first < n_layers) cost[(size_t) kv.first] += (double) kv.second.blob() * n_expert;
    }
    int cur = 0;
    cudaGetDevice(&cur);
    std::vector<double> cap;
    for (int d : devs) {
        size_t fr = 0, tot = 0;
        cudaSetDevice(d);
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) cudaGetLastError();
        cap.push_back(std::max(1.0e9, (double) fr - 2.0e9));   // less what a part needs besides its layers' weights
    }
    cudaSetDevice(cur);
    return maya::core::glm_proportional_bounds(cost, cap);
}

// the host's RAM read speed with every CPU reading at once (bytes/s), each thread's slice first touched by that
// thread: what the CPU lanes compute the experts VRAM does not hold from - the split search's price of a miss
static double host_read_bps() {
    const int T = (int) std::max(1u, std::thread::hardware_concurrency());
    const size_t words = ((size_t) 512 << 20) / sizeof(uint64_t);
    std::unique_ptr<uint64_t[]> buf(new (std::nothrow) uint64_t[words]);
    if (!buf) return 0.0;
    constexpr int kReps = 4;   // the first pass touches the pages, the rest are timed
    std::atomic<int> phase{0}, arrived{0};
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> th;
    for (int i = 0; i < T; ++i)
        th.emplace_back([&, i] {
            const size_t a = words * (size_t) i / (size_t) T, b = words * (size_t) (i + 1) / (size_t) T;
            for (int ph = 1; ph <= kReps; ++ph) {
                while (phase.load(std::memory_order_acquire) < ph) std::this_thread::yield();
                uint64_t sum = 0;
                if (ph == 1)
                    for (size_t j = a; j < b; ++j) buf[j] = j;
                else
                    for (size_t j = a; j < b; ++j) sum += buf[j];
                sink.fetch_add(sum, std::memory_order_relaxed);
                arrived.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    double best = 0.0;
    for (int ph = 1; ph <= kReps; ++ph) {
        arrived.store(0);
        const auto t0 = std::chrono::steady_clock::now();
        phase.store(ph, std::memory_order_release);
        while (arrived.load(std::memory_order_acquire) < T) std::this_thread::yield();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ph > 1 && sec > 0) best = std::max(best, (double) (words * sizeof(uint64_t)) / sec);
    }
    for (auto& t : th) t.join();
    return sink.load() == 1 ? best + 1.0 : best;   // (the sum keeps the reads)
}

// ---------------------------------------------------------------- --layer-split auto: Strata's split search
// Every placement of the layers on the GPUs is priced by the decode time it predicts, and the cheapest one that can
// start is taken - Strata's `--layer-split auto` (src/program/generate.cpp), with this engine's own measured terms
// where Strata's are fits to its model:
//   - a part's room for experts: its free VRAM less its layers' dense weights and state at the context (index.txt and
//     the GGUF directory, as load_pack sizes them), the head and the draft block on the last part, its scratch, and
//     the reserve fast_setup keeps (pool_budget: --vram-reserve-mib, or --expert-cache N on the first GPU); the pool
//     gives every layer the same number of slots;
//   - the experts those slots hold: each layer's most routed, their share of its routes read off the usage file's
//     counts (SAGUARO_GLM_USAGE, opt-in; the pack's expert_counts.txt without it; Strata's coverage curve 1 - (1 - f)^3,
//     an EXL3 pack's ^1.4, SAGUARO_SPLIT_COVER_B, without either - that is what Strata has to assume, its profile
//     carries only a ranking);
//   - a layer's time on its card: the bytes it reads (its dense weights and its VRAM experts' share of the routed
//     ones) over the card's memory bandwidth - Strata scales a fitted per-layer time by SMs x clock; and each miss:
//     the expert's bytes over the parts' share of the host's RAM read speed, measured here - the CPU lane computes
//     the experts VRAM does not hold (Strata prices a fitted miss over the PCIe link);
//   - a token: the parts' times added (Strata), the slowest part breaking a tie - except the pipelined decode of a
//     two-part split with the draft block, where the GPUs work on consecutive tokens: there a token costs the slower
//     part (the draft on the last one), and the sum breaks the tie;
//   - the startability gate (Strata #1094): every part keeps its pool's floor and can lend a 512-token prompt chunk.
// Two to four GPUs try every placement (memoised per part and range, as Strata's four-way search); more keep the
// proportional split (glm_auto_bounds) - except a DFlash drafter's pipelined window, whose slowest part paces every
// draft: there a DP over the layers for each cap on the slowest part.  SAGUARO_GLM_SPLIT_LOG=1 prints every
// placement's prediction.
static std::vector<int> glm_search_bounds(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs) {
    std::string err;
    std::vector<std::string> names;
    if (!pack_shard_names(pack_dir, names, err)) return {};
    std::vector<std::unique_ptr<maya::GgufFile>> gfs;
    Glm5Geometry g;
    try {
        for (const auto& nm : names) gfs.emplace_back(new maya::GgufFile(pack_dir + "/../" + nm));
        if (!Glm5Geometry::from_gguf(*gfs[0], g, err)) return {};
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glm split auto: %s - the split by free VRAM instead\n", e.what());
        return {};
    }
    const int L = g.n_layers, n = (int) devs.size();
    if (n < 2 || L < n) return {};
    const bool fast = getenv("SAGUARO_GLM_SLOW") == nullptr;
    const auto find = [&](const std::string& nm) -> const maya::TensorInfo* {
        for (const auto& gf : gfs)
            if (const maya::TensorInfo* t = gf->find(nm)) return t;
        return nullptr;
    };
    const auto tensor_bytes = [](const maya::TensorInfo* t) {
        return (double) ggml_row_size((ggml_type) t->type, t->shape[0]) * (double) (t->elements() / t->shape[0]);
    };
    Exl3Table xtab;   // an EXL3 pack: its matrices (index kind x) and experts
    {
        std::string xe;
        exl3_table(pack_dir, xtab, xe);
    }
    // the dense weights: per layer, the rows every part loads, the head's (the last part) and token_embd (the first,
    // off the fast path)
    std::vector<double> dense((size_t) L + 1, 0.0);
    double common = 0, head = 0, embd = 0;
    {
        std::ifstream ix(pack_dir + "/index.txt");
        std::string line;
        while (std::getline(ix, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string nm, served, kind;
            ss >> nm >> served >> kind;
            const maya::TensorInfo* t = find(nm);
            const auto xm = xtab.mats.find(nm);
            if (t == nullptr && (kind != "x" || xm == xtab.mats.end())) continue;
            const double b = kind == "x" ? (double) xm->second.vram() : (double) pack_row_vram(nm, kind, t, fast);
            if (nm.rfind("blk.", 0) == 0) {
                const int il = std::atoi(nm.c_str() + 4);
                if (il >= 0 && il < L) dense[(size_t) il] += b;
            } else if (nm == "output.weight" || nm == "output_norm.weight") {
                head += b;
            } else if (nm == "token_embd.weight") {
                embd += b;
            } else {
                common += b;
            }
        }
    }
    // the state at the context, as load_pack lays it out
    const double max_pools = (double) (max_ctx / g.idx_kpool);
    // (KV streaming: VRAM slots for kv_cells positions; the prompt path borrows a staging copy of one layer's cache)
    const int64_t kv_cells = fast ? Glm5Model::kv_resident_cells(g.idx_kpool, max_ctx) : 0;
    const double lat_rows = (double) (kv_cells > 0 ? kv_cells : max_ctx);
    const double lat = fast ? (double) g.kv_lora * lat_rows / 2 : (double) g.kv_lora * lat_rows;
    const size_t kv_stage = kv_cells > 0 ? (size_t) g.kv_lora * 2 * (size_t) max_ctx : 0;
    // the fast path's pooled indexer keys start at kPoolCachePositions' pools and grow on use (static side arena,
    // elastic reservation backed as written): the start is what the load holds, so that is what the start prices
    const double pool_price =
        fast ? std::min(max_pools, (double) glmfast::kPoolCachePositions / (double) std::max(1, g.idx_kpool))
             : max_pools;
    double dsa_state = 4.0 * (lat + 2.0 * g.idx_key * (double) max_ctx + (double) g.idx_key * pool_price);
    double kda_state = 4.0 * ((double) g.d_inner() * g.kda_head_dim + 3.0 * g.d_inner() * (g.d_conv - 1));
    // a DFlash drafter (SAGUARO_GLM_DFLASH): its file and ring on the last part; every part keeps the verify window's
    // buffers - per KDA layer its state backup and the window's inputs, and ~32 MB of rows and logits
    double dflash = 0, win_kda = 0, win_fixed = 0;
    if (const char* df = getenv("SAGUARO_GLM_DFLASH"); df != nullptr && df[0] != '\0') {
        std::error_code ec;
        const auto fsz = std::filesystem::file_size(df, ec);
        dflash = (ec ? 0.0 : (double) fsz) + (double) (96u << 20);
        win_kda = kda_state + 4.0 * Glm5Model::kWinMax * (3.0 * g.d_inner() + 2.0 * g.kda_head_dim + g.n_head);
        win_fixed = (double) (32u << 20);
    }
    // elastic contexts (glm_multi.cu): the first sequence's fixed part (its KDA states and snapshot, its DSA index rings)
    // is backed at load; the other sequences and every context-sized cache come out of the budget per card - with the
    // elastic pool a fixed amount, without it one whole context's (per DSA layer)
    double el_card = 0.0;
    // (load_pack lays the state out elastically unless SAGUARO_GLM_ELASTIC says off - CUDA's virtual memory, and
    //  since G20 ROCm's too where this build has hipMemCreate / hipMemMap (SAGUARO_GLM_HIP_VMM, src/core/
    //  glm_multi.cu); on a HIP build without them the static layout above is what loads whatever the environment
    //  says, so the split must price it)
#if defined(MAYA_USE_HIP) && !defined(SAGUARO_GLM_HIP_VMM)
    const bool el_plan = false;
#else
    const bool el_plan = glmfast::glm_env_default_on(getenv("SAGUARO_GLM_ELASTIC"));   // (the same words as load_pack)
#endif
    if (fast && el_plan) {
        // (G21) the same price for both streamed or not: the load holds the first sequence's fixed part; with
        // --kv-streaming (kv_cells > 0) the ring's rows (lat, at lat_rows = the resident cells) and the pooled keys'
        // rows are reservation address space until a conversation claims them, and the context's latent rows are
        // pinned host RAM - the split prices neither as card memory, as it prices no other growing region
        const double ring = (double) std::min<int64_t>(max_ctx, glmfast::kScoreGridPositions);
        const double grow = 4.0 * (lat + (double) g.idx_key * max_pools);
        const char* kv = getenv("SAGUARO_GLM_ELASTIC_KV_GB");
        const char* pv = getenv("SAGUARO_GLM_ELASTIC_POOL");
        const bool pool_on = pv == nullptr || std::atoi(pv) != 0;
        // (only the first sequence's fixed part - its state and its snapshot - is backed at load; the others' when a
        // conversation is in them, out of the budget)
        dsa_state = 4.0 * 2.0 * g.idx_key * ring + (kv || pool_on ? 0.0 : grow);
        kda_state *= 2.0;
        el_card = kv ? std::atof(kv) * 1e9 : pool_on ? (double) (250u << 20) : 0.0;
    }
    // the experts: a layer's blob and its VRAM slot's stride (native_experts.txt)
    std::vector<double> blob((size_t) L + 1, 0.0), stride((size_t) L + 1, 0.0);
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long il = -1, gu = 0, dt = 0, off = 0, b = 0;
            if (!(ss >> il >> gu >> dt >> off >> b) || il < 0 || il >= L) continue;
            blob[(size_t) il] = (double) b;
            stride[(size_t) il] = (double) glmfast::expert_stride((size_t) b, (int) gu, (int) dt);
        }
        for (const auto& kv : xtab.layers)
            if (kv.first >= 0 && kv.first < L) {
                blob[(size_t) kv.first] = (double) kv.second.blob();
                stride[(size_t) kv.first] = (double) glmfast::expert_stride(
                    (size_t) kv.second.blob(), maya::kernels::exl3::kTypeEXL3, maya::kernels::exl3::kTypeEXL3);
            }
    }
    // the NextN draft block: the last part of a two-part split carries it (load_pack), from the model's GGUF or
    // SAGUARO_GLM_MTP_GGUF's; the pipelined decode drafts with it once a token
    bool mtp = false;
    double mtp_dense = 0;
    std::unique_ptr<maya::GgufFile> extra;
    if (fast && n == 2 && !maya::platform::env_switch("SAGUARO_GLM_NO_MTP")) {
        const std::string P = "blk." + std::to_string(L) + ".";
        const char* mg = getenv("SAGUARO_GLM_MTP_GGUF");
        if (find(P + "nextn.eh_proj.weight") == nullptr && mg != nullptr && mg[0] != '\0') try {
                extra.reset(new maya::GgufFile(mg));
            } catch (const std::exception&) {
                extra.reset();
            }
        const auto findm = [&](const std::string& nm) -> const maya::TensorInfo* {
            if (const maya::TensorInfo* t = find(nm)) return t;
            return extra ? extra->find(nm) : nullptr;
        };
        uint64_t b = 0;
        std::string e2;
        const maya::TensorInfo* tg = findm(P + "ffn_gate_exps.weight");
        const maya::TensorInfo* tu = findm(P + "ffn_up_exps.weight");
        const maya::TensorInfo* td = findm(P + "ffn_down_exps.weight");
        if ((g.nextn > 0 || extra) && findm(P + "nextn.eh_proj.weight") != nullptr && tg && tu && td &&
            mtp_dense_vram(findm, L, b, e2)) {
            blob[(size_t) L] = (tensor_bytes(tg) + tensor_bytes(tu) + tensor_bytes(td)) / g.n_expert;
            stride[(size_t) L] = (double) glmfast::expert_stride((size_t) blob[(size_t) L], (int) tg->type, (int) td->type);
            mtp_dense = (double) b;
            mtp = true;
        } else if (g.nextn > 0 && xtab.mats.count(P + "nextn.eh_proj.weight") && xtab.layers.count(L)) {
            // an EXL3 pack: the block's matrices and experts from exl3.txt, its floats from the GGUF (as load_mtp)
            double d = 0;
            for (const char* nm : kMtpRaw)
                if (const auto it = xtab.mats.find(P + nm); it != xtab.mats.end()) d += (double) it->second.vram();
            for (const char* nm : kMtpB16) {
                if (const auto it = xtab.mats.find(P + nm); it != xtab.mats.end()) d += (double) it->second.vram();
                else if (const maya::TensorInfo* t = find(P + nm)) d += (double) t->elements() * 2;
            }
            for (const char* nm : kMtpF32)
                if (const maya::TensorInfo* t = find(P + nm)) d += (double) t->elements() * 4;
            blob[(size_t) L] = (double) xtab.layers.at(L).blob();
            stride[(size_t) L] = (double) glmfast::expert_stride((size_t) xtab.layers.at(L).blob(),
                                                                 maya::kernels::exl3::kTypeEXL3,
                                                                 maya::kernels::exl3::kTypeEXL3);
            mtp_dense = d;
            mtp = true;
        }
    }
    const bool pipelined = n == 2 && mtp && !maya::platform::env_switch("SAGUARO_GLM_NO_SPEC");
    // a DFlash drafter's pipelined window (dflash_pipelined): the anchor crosses every part, and each draft kept behind
    // it costs about the slowest part, so a round of a kept drafts costs sum + a * slowest for a + 1 tokens (a ~1.5 at
    // the pipelined window's default cut); the batched one crosses the parts in turn (the parts added)
    const bool df_pipe = dflash > 0 && dflash_pipelined(n);
    constexpr double kDfKept = 1.5;
    // ... and there each layer also costs a fixed time a token beyond its reads (launches, the CPU lane's answer, the
    // hops): Maya-L over 9 GPUs measured ~0.78 ms a layer on a 5060 Ti and ~0.59 on the 3090 (2.1x its bandwidth),
    // ~0.4 ms of it fixed - priced by reads alone the 3090 took 10 layers and paced every draft (5.9 ms a kept draft;
    // 8 layers: 4.9 ms, 57.1 / 58.9 -> 61.6 / 63.1 tok/s).  SAGUARO_GLM_SPLIT_LAYER_MS overrides it
    const double layer_fixed = !df_pipe ? 0.0
                               : getenv("SAGUARO_GLM_SPLIT_LAYER_MS") ? std::atof(getenv("SAGUARO_GLM_SPLIT_LAYER_MS"))
                                                                     : 0.4;
    // each layer's routes per expert: the usage file (opt-in), else the pack's routing profile
    std::vector<std::vector<double>> cnt((size_t) L + 1);
    {
        const std::string up = glmfast::usage_file();
        std::ifstream uf(up);
        std::string line;
        while (!up.empty() && std::getline(uf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < 0 || il > L) continue;
            std::string kv;
            cnt[(size_t) il].assign((size_t) g.n_expert, 0.0);
            while (ss >> kv) {
                const size_t c = kv.find(':');
                const int e = c == std::string::npos ? -1 : std::atoi(kv.c_str());
                if (e >= 0 && e < g.n_expert) cnt[(size_t) il][(size_t) e] = std::atof(kv.c_str() + c + 1);
            }
        }
        std::ifstream cf(pack_dir + "/expert_counts.txt");
        while (std::getline(cf, line)) {
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < 0 || il > L || !cnt[(size_t) il].empty()) continue;
            double c = 0;
            while (ss >> c) cnt[(size_t) il].push_back(c);
        }
    }
    // cover[l][s]: the share of layer l's routes its s most routed experts take
    std::vector<std::vector<double>> cover((size_t) L + 1);
    for (int l = 0; l <= L; ++l) {
        std::vector<double> c = cnt[(size_t) l];
        const double tot = std::accumulate(c.begin(), c.end(), 0.0);
        if (tot <= 0) continue;
        std::sort(c.rbegin(), c.rend());
        cover[(size_t) l].assign(c.size() + 1, 0.0);
        for (size_t i = 0; i < c.size(); ++i) cover[(size_t) l][i + 1] = cover[(size_t) l][i] + c[i] / tot;
    }
    // (an EXL3 pack: 1.4 - its experts are bigger, a card holds fewer of a layer's, and there the routes are flatter
    // than the curve at 3: EXL3-4.05bpw over 9 GPUs held 80% of a 5060 Ti layer's experts and hit VRAM on 89-96% of
    // its routes, the curve's 1.4, not 99%.  At 3 the DFlash split kept the 3090 to 7 layers with 8 GB of it idle,
    // the misses on the CPU lane: 63.8 / 32.6 / 64.4 tok/s; at 1.4 9 layers, 79.8 / 40.4 / 81.9)
    const double cover_b = getenv("SAGUARO_SPLIT_COVER_B") ? std::atof(getenv("SAGUARO_SPLIT_COVER_B"))
                           : !xtab.layers.empty()         ? 1.4
                                                          : 3.0;
    const auto held_share = [&](int l, int64_t s) -> double {
        s = std::clamp<int64_t>(s, 0, g.n_expert);
        const auto& cv = cover[(size_t) l];
        if (!cv.empty()) return cv[(size_t) std::min<int64_t>(s, (int64_t) cv.size() - 1)];
        return 1.0 - std::pow(1.0 - (double) s / g.n_expert, cover_b);
    };
    // the cards: free VRAM, memory bandwidth (the bus: 2 x memory clock x width); the host's RAM read speed
    struct Card {
        int dev;
        double free, total, bw;
        std::string name;
    };
    std::vector<Card> cards;
    int cur = 0;
    cudaGetDevice(&cur);
    for (int d : devs) {
        Card c{d, 0, 0, 0, ""};
        size_t fr = 0, tot = 0;
        cudaSetDevice(d);
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) cudaGetLastError();
        int khz = 0, bits = 0;
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, d) != cudaSuccess) khz = 0;
        if (cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, d) != cudaSuccess) bits = 0;
        cudaGetLastError();
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) c.name = prop.name;
        cudaGetLastError();
        c.free = (double) fr;
        c.total = (double) tot;
        c.bw = 2.0 * (double) khz * 1e3 * (double) bits / 8.0;
        cards.push_back(c);
    }
    cudaSetDevice(cur);
    for (auto& c : cards)
        if (c.bw <= 0) c.bw = 1e11;   // (no reading: every card the same, and the misses decide)
    const double host_bps = host_read_bps();
    // each part's lane, all at once - except under a DFlash pipelined window (3+ GPUs): there ONE pool serves every
    // part's misses as they come (fast_setup), at about half the host's all-core read speed (Maya-L over 9 GPUs: 0.14-
    // 0.27 ms an 8.7 MB expert, 32-62 GB/s of 77; the host's / 9 priced a miss at ~1 ms and kept the 5060 Tis to the
    // layers their pools held whole, the 3090 to 9-10)
    const double miss_bps =
        std::max(1e9, (host_bps > 0 ? host_bps : 2e10) / (df_pipe ? 2.0 : (double) n));
    double max_stride = 0;
    for (double st : stride) max_stride = std::max(max_stride, st);
    const double fixed = 8.0 * max_stride + (double) (256u << 20);   // the scratch slots and the activations
    constexpr int kSparesHere = 3;   // gf::kSpares: slots that hold no resident expert
    const int64_t keep = g.n_exp_used + kSparesHere + 2;
    const auto moe_layer = [&](int l) { return l >= g.dense_lead && blob[(size_t) l] > 0; };
    struct Eval {
        double ms = 0, routes = 0, hits = 0;
        int64_t per = 0;
        bool ok = false;
    };
    // part i running layers [lb, le), memoised (a part's fill and time depend on its own range and card only)
    std::map<std::tuple<int, int, int>, Eval> memo;
    const auto stage = [&](int i, int lb, int le) -> Eval {
        const auto key = std::make_tuple(i, lb, le);
        if (const auto it = memo.find(key); it != memo.end()) return it->second;
        const bool last = i == n - 1;
        const Card& c = cards[(size_t) i];
        double used = common + fixed + 4.0 * 2 * g.hc * g.n_embd + (i == 0 ? embd : 0.0) + win_fixed + el_card;
        double bsum = 0, ssum = 0, smax = 0;
        bool kda = false, dsa = false, dense_ffn = false, moe = false;
        for (int l = lb; l < le; ++l) {
            used += dense[(size_t) l] + (g.is_recr(l) ? kda_state + win_kda : dsa_state);
            (g.is_recr(l) ? kda : dsa) = true;
            if (moe_layer(l)) {
                bsum += blob[(size_t) l];
                ssum += stride[(size_t) l];
                smax = std::max(smax, stride[(size_t) l]);
                moe = true;
            } else {
                dense_ffn = true;
            }
        }
        if (last) {
            used += head + dflash;
            if (mtp) {
                used += mtp_dense + dsa_state;
                bsum += blob[(size_t) L];
                ssum += stride[(size_t) L];
                smax = std::max(smax, stride[(size_t) L]);
                dsa = true;
            }
        }
        const double room =
            c.free > used ? (double) Glm5Model::pool_budget((size_t) (c.free - used), (size_t) c.total, i,
                                                            (size_t) ((double) keep * ssum), (size_t) smax).avail
                          : 0.0;
        Eval ev;
        ev.per = bsum > 0 ? std::min<int64_t>(g.n_expert, (int64_t) (room / bsum)) : 0;
        while (ev.per > 0 && (double) ev.per * ssum > room) --ev.per;
        // startable: the pool's floor, and a 512-token prompt chunk lent at --prefill auto's cap
        ev.ok = ssum == 0 || ev.per >= keep;
        if (ev.ok && ssum > 0) {
            const double need = (double) glm_prefill_lend_bytes(g, 512, kda, dsa, dense_ffn, moe, last && mtp, max_ctx,
                                                                (size_t) smax, dsa ? kv_stage : 0);
            const int64_t k = (int64_t) std::ceil(need / ssum);
            ev.ok = k + keep <= ev.per && k * 100 <= 90 * ev.per;
        }
        // a token on this part: each layer's reads over the card's bandwidth, its misses over the lane's share
        const int64_t held = std::max<int64_t>(0, ev.per - kSparesHere);
        const auto layer_ms = [&](int l, double dense_b) {
            double gpu = dense_b, cpu = 0;
            if (l == L || moe_layer(l)) {
                const double h = g.n_exp_used * held_share(l, held);
                gpu += h * blob[(size_t) l];
                cpu = (g.n_exp_used - h) * blob[(size_t) l];
                ev.hits += h;
                ev.routes += g.n_exp_used;
            }
            return 1e3 * (gpu / c.bw + cpu / miss_bps) + layer_fixed;
        };
        for (int l = lb; l < le; ++l) ev.ms += layer_ms(l, dense[(size_t) l]);
        if (last) {
            ev.ms += 1e3 * head / c.bw;
            if (pipelined) ev.ms += layer_ms(L, mtp_dense);   // the draft, once a token
        }
        memo[key] = ev;
        return ev;
    };
    // a placement: {objective, tie-break, startable}; parts' times in `ms`
    const auto price = [&](const std::vector<int>& b, std::vector<Eval>& ev, double& obj, double& tie) -> bool {
        ev.clear();
        double sum = 0, slow = 0;
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            const int lb = i == 0 ? 0 : b[(size_t) i - 1], le = i + 1 < n ? b[(size_t) i] : L;
            ev.push_back(stage(i, lb, le));
            sum += ev.back().ms;
            slow = std::max(slow, ev.back().ms);
            ok = ok && ev.back().ok;
        }
        obj = pipelined ? slow : df_pipe ? (sum + kDfKept * slow) / (1.0 + kDfKept) : sum;
        tie = pipelined ? sum : slow;
        return ok;
    };
    static const bool split_log = getenv("SAGUARO_GLM_SPLIT_LOG") != nullptr;
    std::vector<int> best, best_any, b((size_t) n - 1);
    double best_obj = 1e30, best_tie = 1e30, any_obj = 1e30, any_tie = 1e30;
    const double eps = 1e-6;
    std::vector<Eval> ev;
    const auto consider = [&]() {
        double obj = 0, tie = 0;
        const bool ok = price(b, ev, obj, tie);
        if (split_log) {
            std::string s;
            for (int k : b) s += (s.empty() ? "" : ",") + std::to_string(k);
            std::fprintf(stderr, "glm split auto: %s -> %.2f ms%s\n", s.c_str(), obj, ok ? "" : " (cannot start)");
        }
        const auto better = [&](double o, double t, double bo, double bt) {
            return o < bo - eps || (o <= bo + eps && t < bt - eps);
        };
        if (better(obj, tie, any_obj, any_tie)) { best_any = b; any_obj = obj; any_tie = tie; }
        if (ok && better(obj, tie, best_obj, best_tie)) { best = b; best_obj = obj; best_tie = tie; }
    };
    if (n == 2) {
        for (int k = 1; k < L; ++k) { b = {k}; consider(); }
    } else if (n == 3) {
        for (int k1 = 1; k1 + 1 < L; ++k1)
            for (int k2 = k1 + 1; k2 < L; ++k2) { b = {k1, k2}; consider(); }
    } else if (n == 4) {
        for (int k1 = 1; k1 + 2 < L; ++k1)
            for (int k2 = k1 + 1; k2 + 1 < L; ++k2)
                for (int k3 = k2 + 1; k3 < L; ++k3) { b = {k1, k2, k3}; consider(); }
    } else if (df_pipe) {
        // more parts, a DFlash pipelined window: too many placements to try, so for each cap on the slowest part a DP
        // over the layers finds the least sum whose parts all fit under it (part i on [lb, le), every part a layer
        // at least); the caps are the part times seen (up to 400 of them, spread over their range)
        std::vector<double> caps;
        for (int i = 0; i < n; ++i)
            for (int lb = i == 0 ? 0 : i; lb + (n - i) <= L && (i > 0 || lb == 0); ++lb)
                for (int le = lb + 1; le + (n - 1 - i) <= L; ++le) {
                    if (i == n - 1 && le != L) continue;
                    const Eval e = stage(i, lb, le);
                    if (e.ok) caps.push_back(e.ms);
                }
        std::sort(caps.begin(), caps.end());
        caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
        const size_t nq = std::min<size_t>(caps.size(), 400);
        const double inf = 1e30;
        const size_t W = (size_t) L + 1;
        std::vector<double> f((size_t) (n + 1) * W);
        std::vector<int> from((size_t) (n + 1) * W, 0);
        for (size_t q = 0; q < nq; ++q) {
            const double cap = caps[nq < 2 ? 0 : q * (caps.size() - 1) / (nq - 1)];
            std::fill(f.begin(), f.end(), inf);
            f[0] = 0;   // f[i W + l]: the first i parts over layers [0, l)
            for (int i = 0; i < n; ++i)
                for (int lb = i; lb + (n - i) <= L; ++lb) {
                    const double base = f[(size_t) i * W + lb];
                    if (base >= inf) continue;
                    for (int le = lb + 1; le + (n - 1 - i) <= L; ++le) {
                        if (i == n - 1 && le != L) continue;
                        const Eval e = stage(i, lb, le);
                        if (!e.ok || e.ms > cap) continue;
                        double& t = f[(size_t) (i + 1) * W + le];
                        if (base + e.ms < t) {
                            t = base + e.ms;
                            from[(size_t) (i + 1) * W + le] = lb;
                        }
                    }
                }
            if (f[(size_t) n * W + L] >= inf) continue;
            for (int i = n, l = L; i > 1; --i) {
                l = from[(size_t) i * W + l];
                b[(size_t) i - 2] = l;
            }
            consider();
        }
    } else {
        return {};
    }
    for (const auto& c : cards)
        std::fprintf(stderr, "glm split auto: CUDA%d (%s) memory %.0f GB/s, %.2f GB free\n", c.dev, c.name.c_str(),
                     c.bw / 1e9, c.free / 1073741824.0);
    std::fprintf(stderr, "glm split auto: the host reads RAM at %.0f GB/s (a part's CPU lane: %.0f); the routes from %s; "
                         "%s\n", host_bps / 1e9, miss_bps / 1e9,
                 cover[3].empty() ? "the default coverage curve (no usage counts)" : "the usage counts",
                 pipelined ? "the pipelined decode: a token costs the slower part"
                 : df_pipe ? "the DFlash pipelined window: a round of a kept drafts costs the parts added + a x the slowest"
                           : "a token costs the parts added");
    if (best.empty()) {
        if (best_any.empty()) return {};
        std::fprintf(stderr, "glm split auto: WARNING no placement leaves every part its pool's floor and a 512-token "
                             "prompt chunk - the fastest one anyway (a smaller --max-context leaves more room)\n");
        best = best_any;
    }
    double obj = 0, tie = 0;
    price(best, ev, obj, tie);
    std::string where, parts;
    double hits = 0, routes = 0;
    for (int i = 0; i < n; ++i) {
        const int lb = i == 0 ? 0 : best[(size_t) i - 1], le = i + 1 < n ? best[(size_t) i] : L;
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s[%d, %d) on CUDA%d", i ? ", " : "", lb, le, cards[(size_t) i].dev);
        where += buf;
        std::snprintf(buf, sizeof buf, "%sCUDA%d %.1f ms, %lld slots a layer", i ? " | " : "", cards[(size_t) i].dev,
                      ev[(size_t) i].ms, (long long) ev[(size_t) i].per);
        parts += buf;
        hits += ev[(size_t) i].hits;
        routes += ev[(size_t) i].routes;
    }
    std::fprintf(stderr, "glm split auto: layers %s - a token %.1f ms predicted (%s), %.0f%% of the routed experts in "
                         "VRAM\n", where.c_str(), obj, parts.c_str(), routes > 0 ? 100.0 * hits / routes : 0.0);
    return best;
}
