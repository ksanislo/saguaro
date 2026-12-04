    // ---- DFlash2 drafting (q36_dflash.cuh, DESIGN-qwen4-dflash.md); this file is included inside struct Engine.
    // The drafter runs on the GPU of the head (tail()); every forward of committed rows hands it the mean of the
    // hyper-connection streams after its target layers (df_capture in q4_layers, then df_after / df_push_rows), each
    // conversation's rows to its own ring.  A verify window's rows go in after the decision: only the kept ones.
    std::unique_ptr<strata::qwen35::dflash::Drafter> dfl;   // (the first engine's)
    int df_d = 0;                  // drafts a step (0: off; at most 7)
    float df_conf = 0.0f;          // a window ends where the product of the selector's probabilities falls below this
    int df_batch_max = 0;          // conversations that may draft together (0: alone only)
    float* df_tap = nullptr;       // where this engine's layers write their taps: [df_cap][df_ld] (the tail's: the drafter's own)
    int64_t df_ld = 0;
    int df_cap = 0, df_skip = 0;   // rows the buffer holds; rows of the last forward before its first captured one
    std::vector<int> df_col, df_glob;   // per layer: its column in df_tap (-1: none); per column: the drafter's tap index
    int32_t *df_tok0 = nullptr, *df_htok = nullptr;   // (split) the anchors on the first GPU, and their pinned staging
    float *df_emb0 = nullptr, *df_embT = nullptr;     // (split) their embeddings there, then on the drafter's GPU
    int df_last_offered = 0;
    long long df_steps = 0, df_offered = 0, df_accepted = 0;
    bool df_on() const { return dfl != nullptr; }

    /// After layer l of a forward of T rows: its tap (the last df_cap rows) when the drafter reads this layer.
    void df_capture(size_t l, int T) {
        if (l >= df_col.size() || df_col[l] < 0) return;
        const int keep = std::min(T, df_cap);
        df_skip = T - keep;
        strata::qwen35::dflash::tap_mean(x, df_skip, keep, (int) m->g.n_embd, (int) m->g.hc, df_tap, df_ld, df_col[l], st);
    }
    /// Every engine's tap buffer and columns (call on the first engine before place_experts; the drafter is loaded).
    bool df_setup(std::string& err) {
        const auto& c = dfl->cfg();
        const int N = (int) m->g.n_embd;
        if (!m->q4 || c.N != N || c.vocab > m->g.n_vocab || m->g.hc < 1) { err = "dflash: the drafter is not for this model"; return false; }
        for (int t : c.taps)
            if (t < 0 || t >= (int) m->layers.size()) { err = "dflash: a target layer past the model's"; return false; }
        const int cap = std::min(tmax, 2048);
        if (!dfl->set_cap(cap, err)) return false;
        Engine& T = tail();
        for (Engine* e : all_engines()) {
            e->df_col.assign(m->layers.size(), -1);
            e->df_glob.clear();
            e->df_cap = cap;
            for (size_t k = 0; k < c.taps.size(); ++k) {
                const size_t l = (size_t) c.taps[k];
                if (!e->in_range(l)) continue;
                e->df_col[l] = e == &T ? (int) k : (int) e->df_glob.size();
                e->df_glob.push_back((int) k);
            }
            if (e == &T) {
                e->df_tap = dfl->taps();
                e->df_ld = dfl->tap_ld();
            } else if (!e->df_glob.empty()) {
                CK(cudaSetDevice(e->dev));
                e->df_ld = (int64_t) e->df_glob.size() * N;
                CK(cudaMalloc((void**) &e->df_tap, (size_t) cap * e->df_ld * 4));
            }
        }
        CK(cudaSetDevice(dev));
        if (m->ple.layer >= 0 && !ple_hist_save) ple_hist_save = dalloc((size_t) m->ple.hist * m->g.hc_dim() + 1);   // (df_step's)
        // the mask token's embedding (the first GPU embeds), then the anchors': in the block on one GPU, else made here
        CK(cudaMalloc((void**) &df_tok0, 8 * 4));
        CK(cudaMalloc((void**) &df_emb0, (size_t) 8 * N * 4));
        CK(cudaHostAlloc((void**) &df_htok, 8 * 4, cudaHostAllocPortable));
        df_htok[0] = c.mask;
        CK(cudaMemcpy(df_tok0, df_htok, 4, cudaMemcpyHostToDevice));
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, df_tok0, 1, N, df_emb0, st);
        CK(cudaStreamSynchronize(st));
        int64_t rows = m->g.n_vocab;
        if (const char* v = std::getenv("SAGUARO_Q36_DFLASH_VOCAB")) rows = std::max<int64_t>(16, std::min<int64_t>(rows, std::atoll(v)));
        CK(cudaSetDevice(T.dev));
        const bool ok = dfl->bind(m->head.type, m->head.d, std::min<int64_t>(rows, c.vocab), df_emb0, err);
        if (ok && &T != this) CK(cudaMalloc((void**) &df_embT, (size_t) 8 * N * 4));
        CK(cudaSetDevice(dev));
        if (!ok) return false;
        if (&T == this)
            dfl->embed = [this](const int32_t* tok, float* out, cudaStream_t cs) {
                K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, 1, (int) m->g.n_embd, out, cs);
            };
        return true;
    }
    /// (split) Every other GPU's tap columns of the last forward into the drafter's buffer, on the tail's stream (after
    /// their layers by the hand-over chain); those GPUs wait for the copies before their buffers are written again.
    void df_gather(int T) {
        Engine& t = tail();
        if (&t == this && parts.empty()) return;
        const int rows = std::min(T, df_cap);
        const int N = (int) m->g.n_embd;
        CK(cudaSetDevice(t.dev));
        for (Engine* e : all_engines()) {
            if (e == &t || e->df_glob.empty()) continue;
            for (size_t c = 0; c < e->df_glob.size(); ++c)
                CK(cudaMemcpy2DAsync(t.df_tap + (size_t) e->df_glob[c] * N, (size_t) t.df_ld * 4, e->df_tap + c * N, (size_t) e->df_ld * 4,
                                     (size_t) N * 4, (size_t) rows, cudaMemcpyDefault, t.st));
            wait_for(t, *e);
        }
        CK(cudaSetDevice(dev));
    }
    /// Rows [r0, r0 + n) of the last forward's taps (gathered) into session s's ring, for positions p0 ...
    void df_push_rows(int s, int r0, int64_t p0, int n) {
        if (n <= 0) return;
        Engine& t = tail();
        std::string err;
        CK(cudaSetDevice(t.dev));
        const bool ok = dfl->push(s, dfl->taps() + (size_t) r0 * dfl->tap_ld(), p0, n, t.st, err);
        CK(cudaSetDevice(dev));
        if (!ok) { std::fprintf(stderr, "saguaro q36: %s\n", err.c_str()); std::exit(1); }
    }
    /// After a forward of T committed rows of the current session at p0 (a prompt chunk, a decode step): those from
    /// position `from` on go to its ring.
    void df_after(int64_t p0, int T, int64_t from) {
        df_gather(T);
        const int keep = std::min(T, df_cap);
        const int64_t q0 = p0 + T - keep, a = std::max(q0, from);
        if (a < p0 + T) df_push_rows(cur, (int) (a - q0), a, (int) (p0 + T - a));
    }
    /// After a plain batch window (run_rows without verify, the sessions' positions not moved yet): each group's rows.
    void df_after_rows(const Group* gr, int G) {
        int T = 0;
        for (int g = 0; g < G; ++g) T += gr[g].n;
        df_gather(T);
        for (int g = 0, r = 0; g < G; r += gr[g].n, ++g) df_push_rows(gr[g].slot, r, sess[(size_t) gr[g].slot].pos, gr[g].n);
    }
    void df_forget(int s) {
        if (dfl) dfl->forget(s);
    }
    /// The drafts of several sessions' next blocks: anchor tok at position pos of session sess, each.
    bool df_draft(strata::qwen35::dflash::Drafter::Req* rq, int n, std::string& err) {
        Engine& t = tail();
        for (int i0 = 0; i0 < n; i0 += 8) {
            const int k = std::min(8, n - i0);
            if (&t != this) {   // the anchors' rows from the first GPU's embedding
                CK(cudaStreamSynchronize(st));
                for (int i = 0; i < k; ++i) df_htok[i] = rq[i0 + i].anchor;
                CK(cudaMemcpyAsync(df_tok0, df_htok, (size_t) k * 4, cudaMemcpyHostToDevice, st));
                K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, df_tok0, k, (int) m->g.n_embd, df_emb0, st);
                handoff(*this, t, {{df_emb0, df_embT, (size_t) k * m->g.n_embd * 4}});
                for (int i = 0; i < k; ++i) rq[i0 + i].emb = df_embT + (size_t) i * m->g.n_embd;
            }
            CK(cudaSetDevice(t.dev));
            const bool ok = dfl->draft(rq + i0, k, t.st, err);
            CK(cudaSetDevice(dev));
            if (!ok) return false;
        }
        return true;
    }
    /// The drafts of a block kept: up to D, cut where the product of their probabilities falls below df_conf.
    int df_window(const strata::qwen35::dflash::Drafter::Req& r, int D) const {
        D = std::min(D, strata::qwen35::dflash::Drafter::kDrafts);
        if (df_conf <= 0.0f) return D;
        float p = 1.0f;
        for (int i = 0; i < D; ++i) {
            p *= r.probs[i];
            if (p < df_conf) return i;
        }
        return D;
    }

    // A request alone: the drafts a step by the measured cost - expected tokens (1 + sum over j <= D of the product of the
    // per-position acceptance rates) per ms (a verify window's EMA time at its rows + the drafter's block); a neighbour
    // re-measured every 16 steps.  SAGUARO_Q36_DFLASH_SOLO_D=d fixes d.
    double df_hit[8] = {}, df_try[8] = {}, df_vms[kVerify + 1] = {}, df_bms = 0;
    long long df_probe = 0;
    int df_pick_d(int Dmax) {
        static const int fixed = std::getenv("SAGUARO_Q36_DFLASH_SOLO_D") ? std::atoi(std::getenv("SAGUARO_Q36_DFLASH_SOLO_D")) : -1;
        if (fixed >= 0 || Dmax <= 0) return std::max(0, std::min(fixed >= 0 ? fixed : Dmax, Dmax));
        auto wcost = [&](int T) {
            int near = -1;
            for (int r = 1; r <= kVerify; ++r)
                if (df_vms[r] > 0 && (near < 0 || std::abs(r - T) < std::abs(near - T))) near = r;
            const auto model = [](int r) { return 1.0 + 0.08 * (r - 1); };
            return near < 0 ? model(T) : df_vms[near] * model(T) / model(near);
        };
        int best = 0;
        double best_rate = 0, e = 1.0, pr = 1.0;
        for (int d = 0; d <= Dmax; ++d) {
            if (d > 0) e += (pr *= df_try[d] > 0.5 ? df_hit[d] / df_try[d] : 0.8);
            const double ms = wcost(d + 1) + (d > 0 ? (df_bms > 0 ? df_bms : 0.1 * wcost(1)) : 0.0);
            if (e / ms > best_rate * 1.02) { best_rate = e / ms; best = d; }
        }
        if (++df_probe % 16 == 0) best = std::max(0, std::min(Dmax, best + ((df_probe / 16) % 2 ? 1 : -1)));
        return best;
    }
    void df_reset_stats() {   // (after warmup: its first, slow step is not a measurement)
        for (int j = 0; j < 8; ++j) df_hit[j] = df_try[j] = 0;
        for (double& v : df_vms) v = 0;
        df_bms = 0;
        df_probe = 0;
        df_steps = df_offered = df_accepted = 0;
        if (dfl) { dfl->rounds = 0; dfl->ms_round = 0; }
    }
    void df_learn(int D, int a, double blk_ms, double win_ms) {
        for (int j = 1; j <= 7; ++j) { df_hit[j] *= 0.98; df_try[j] *= 0.98; }
        for (int j = 1; j <= std::min(a + 1, D); ++j) { df_try[j] += 1; df_hit[j] += j <= a; }
        auto ema = [](double& v, double x) { v = v > 0 ? 0.8 * v + 0.2 * x : x; };
        if (D > 0 && blk_ms > 0) ema(df_bms, blk_ms);
        ema(df_vms[D + 1], win_ms);
    }

    /// One speculative step with the DFlash2 block (spec_step's contract, the drafts from the drafter): x is the next
    /// token (decided, not processed); returns the accepted count a, picks[0 .. a]; df_last_offered the drafts verified.
    int df_step(int x_tok, int D, std::vector<int32_t>& drafts, int32_t* picks, const std::atomic<bool>* cancel = nullptr,
                const std::function<int(int)>* choose = nullptr) {
        if (main_hybrid) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        D = df_pick_d(std::max(0, std::min(D, kVerify - 1)));
        need(cur, pos + D + 1);
        CK(cudaStreamSynchronize(st));
        const auto t_blk = Clock::now();
        strata::qwen35::dflash::Drafter::Req rq;
        rq.sess = cur;
        rq.anchor = x_tok;
        rq.pos = pos;
        std::string err;
        tr(1, "dflash step at cell %lld: the drafter's block", (long long) pos);
        if (D > 0 && !df_draft(&rq, 1, err)) { std::fprintf(stderr, "saguaro q36: %s\n", err.c_str()); std::exit(1); }
        const double blk_ms = D > 0 ? ms_since(t_blk) : 0.0;
        const int D_plan = D;
        D = D > 0 ? df_window(rq, D) : 0;
        drafts.assign(rq.drafts, rq.drafts + D);
        const auto t_win = Clock::now();
        df_last_offered = D;
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        std::vector<int32_t> ple_prev_save;
        if (m->ple.layer >= 0) {
            ple_prev_save = sess[(size_t) cur].ple_prev;
            CK(cudaMemcpyAsync(ple_hist_save, ple_hist, (size_t) m->ple.hist * m->g.hc_dim() * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaStreamSynchronize(st));
            ple_stage(hpin + 16, T);
        }
        rows_deferred = true;
        tr(1, "dflash step: the verify window (%d rows%s)", T, use_graph ? ", graph" : "");
        graph_run(gs().gv[T], [&] { forward(T, pos, T, use_graph, true); });
        rows_deferred = false;
        df_gather(T);
        CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        int a = 0;
        if (choose) {
            const bool cut = cancel != nullptr && cancel->load();
            for (;; ++a) {
                picks[a] = (*choose)(a);
                if (cut || a >= D || picks[a] != drafts[(size_t) a]) break;
            }
        } else {
            while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
            if (cancel != nullptr && cancel->load()) a = 0;
            for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        }
        commit(a + 1);
        if (m->ple.layer >= 0) {
            const int H = (int) m->g.hc_dim();
            CK(cudaMemcpyAsync(ple_hist, ple_hist_save, (size_t) m->ple.hist * H * 4, cudaMemcpyDeviceToDevice, st));
            k_ple_hist_keep<<<grid1(H), kThreads, 0, st>>>(ple_hist, pnorm, a + 1, H, m->ple.hist);
            std::vector<int32_t>& pv = sess[(size_t) cur].ple_prev;
            pv = ple_prev_save;
            for (int i = 0; i <= a; ++i) pv.push_back(i == 0 ? x_tok : drafts[(size_t) i - 1]);
            if ((int) pv.size() > m->ple.ngram - 1) pv.erase(pv.begin(), pv.end() - (m->ple.ngram - 1));
        }
        if (xmain4) CK(cudaMemcpyAsync(hlast, xmain4 + (size_t) a * SW, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
        df_push_rows(cur, 0, pos, a + 1);
        CK(cudaStreamSynchronize(st));
        if (D == D_plan) df_learn(D, a, blk_ms, ms_since(t_win));   // (a window the confidence cut shortened says less about its D)
        pos += a + 1;
        after_rows(a + 1);
        ++df_steps;
        df_offered += D;
        df_accepted += a;
        tr(1, "");
        return a;
    }
