    // ---- DFlash2 while several conversations decode (E.df_d > 0, --batch N); this file is included inside struct Serve.
    // Every window: one drafter block per drafting slot (its next token the anchor), then ONE verify window over every
    // active slot's rows (its next token, then its drafts), each slot keeping its accepted rows; the kept rows' taps go to
    // the slot's ring right after.  Exact as window_spec4: a slot's rows run in sequence on its own state, the kept tokens
    // are its greedy picks (or its own draws, a sampled slot).  Drafts per slot by the measured cost (as plan_drafts).
    double df_blk_ms = 0;   // EMA of one drafter block
    long long dfw_windows = 0, dfw_plain = 0, dfw_offered = 0, dfw_accepted = 0;
    void df_plan(const std::vector<int>& act, std::vector<int>& D) {
        const int S = (int) act.size();
        D.assign((size_t) S, 0);
        if (S > E.df_batch_max) return;
        static const char* fx = std::getenv("SAGUARO_Q36_DFLASH_BATCH_DRAFTS") ? std::getenv("SAGUARO_Q36_DFLASH_BATCH_DRAFTS")
                                                                                 : std::getenv("SAGUARO_Q36_MTP_BATCH_DRAFTS");
        static const int fixed_d = fx ? std::atoi(fx) : -1;
        std::vector<int> cap((size_t) S, 0);
        std::vector<double> p((size_t) S, 0.0);
        int n_cap = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            const Engine::Sess& ss = E.sess[(size_t) act[(size_t) i]];
            if (sl.stop) continue;
            int64_t room = std::min<int64_t>(sl.max_new - sl.produced - 1, (int64_t) E.ctx - ss.pos - 2);
            if (room > 0 && !E.room(act[(size_t) i], ss.pos + std::min<int64_t>(room, E.df_d) + 2)) room = 0;
            cap[(size_t) i] = (int) std::max<int64_t>(0, std::min<int64_t>(E.df_d, room));
            p[(size_t) i] = std::min(0.98, sl.acc_hit / std::max(1e-9, sl.acc_try));
            n_cap += cap[(size_t) i] > 0;
        }
        if (n_cap == 0) return;
        const int dmax = std::min(E.df_d, (Engine::kVerify - S) / n_cap);
        if (dmax <= 0) return;
        auto assign = [&](int d, std::vector<int>& out) {
            out.assign((size_t) S, 0);
            for (int i = 0; i < S; ++i) out[(size_t) i] = std::min(d, cap[(size_t) i]);
        };
        if (fixed_d >= 0) {
            assign(std::min(fixed_d, dmax), D);
            return;
        }
        const double blk = df_blk_ms > 0 ? df_blk_ms : 0.15 * window_cost(1);
        double best_rate = 0.0;
        int best_d = 0;
        std::vector<int> t;
        for (int d = 0; d <= dmax; ++d) {
            assign(d, t);
            int R = S, nd = 0;
            double tokens = 0.0;
            for (int i = 0; i < S; ++i) {
                R += t[(size_t) i];
                double e = 1.0, pj = 1.0;
                for (int j = 0; j < t[(size_t) i]; ++j) e += (pj *= p[(size_t) i]);
                tokens += e;
                nd += t[(size_t) i] > 0;
            }
            const double rate = tokens / (window_cost(R) + nd * blk);
            if (rate > best_rate * 1.02) {
                best_rate = rate;
                best_d = d;
            }
        }
        assign(best_d, D);
    }

    void window_df4() {
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        std::vector<int> D;
        df_plan(act, D);
        std::vector<strata::qwen35::dflash::Drafter::Req> rq;
        std::vector<int> of;
        for (int i = 0; i < S; ++i) {
            if (D[(size_t) i] == 0) continue;
            const int b = act[(size_t) i];
            strata::qwen35::dflash::Drafter::Req r;
            r.sess = b;
            r.anchor = slots[(size_t) b].x;
            r.pos = E.sess[(size_t) b].pos;
            rq.push_back(r);
            of.push_back(i);
        }
        if (rq.empty()) {
            ++dfw_plain;
            window_plain();
            return;
        }
        ++dfw_windows;
        {
            std::string err;
            const auto t0 = Clock::now();
            if (!E.df_draft(rq.data(), (int) rq.size(), err)) { std::fprintf(stderr, "saguaro q36: %s\n", err.c_str()); std::exit(1); }
            ema(df_blk_ms, ms_since(t0) / (double) rq.size());
        }
        std::vector<std::array<int32_t, Engine::kVerify>> dr((size_t) S);
        for (size_t k = 0; k < rq.size(); ++k) {
            const int i = of[k];
            D[(size_t) i] = E.df_window(rq[k], D[(size_t) i]);
            for (int d = 0; d < D[(size_t) i]; ++d) dr[(size_t) i][(size_t) d] = rq[k].drafts[d];
        }
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S), keep((size_t) S, 1);
        std::vector<int64_t> p_at((size_t) S);
        std::vector<std::vector<int32_t>> prev((size_t) S);
        int R = 0;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Engine::Group& g = gr[(size_t) i];
            g.slot = b;
            g.n = 1 + D[(size_t) i];
            g.tok[0] = slots[(size_t) b].x;
            for (int d = 0; d < D[(size_t) i]; ++d) g.tok[d + 1] = dr[(size_t) i][(size_t) d];
            row0[(size_t) i] = R;
            R += g.n;
            p_at[(size_t) i] = E.sess[(size_t) b].pos;
            prev[(size_t) i] = E.sess[(size_t) b].ple_prev;
        }
        const auto tw = Clock::now();
        E.ple_save_rows(gr.data(), S);
        E.run_rows(gr.data(), S, true, false);
        E.df_gather(R);
        std::vector<char> alive((size_t) S, 0);
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[(size_t) i], nd = D[(size_t) i];
            const int32_t* fed = gr[(size_t) i].tok;
            int a = 0;
            int32_t pk[Engine::kVerify];
            if (sl.smp.needs_logits()) {   // (a sampled slot: one draw per row, the drafts before it in the history)
                std::vector<int32_t> hd = sl.hist;
                for (;; ++a) {
                    E.host_logits_row(r0 + a, lg);
                    pk[a] = sample(lg, sl.smp, hd, sl.rng);
                    if (a >= nd || pk[a] != fed[a + 1]) break;
                    hd.push_back(fed[a + 1]);
                }
            } else {
                while (a < nd && E.rows_pick[r0 + a] == fed[a + 1]) ++a;
                for (int j = 0; j <= a; ++j) pk[j] = E.rows_pick[r0 + j];
            }
            if (nd > 0) {
                sl.offered += nd;
                sl.accepted += a;
                dfw_offered += nd;
                dfw_accepted += a;
                sl.acc_hit = 0.85 * sl.acc_hit + a;
                sl.acc_try = 0.85 * sl.acc_try + a + (a < nd ? 1 : 0);
            }
            keep[(size_t) i] = a + 1;
            bool done = false;
            for (int j = 0; j <= a; ++j) {
                const int32_t y = pk[j];
                ss.live.push_back(fed[j]);   // (the state holds every kept row, also past an end of answer)
                if (done) continue;
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : !E.room(b, ss.pos + j + 2) ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "saguaro batch: slot %d: %lld of %lld drafts accepted (DFlash2)\n", b, sl.accepted, sl.offered);
                    sl.active = false;
                    ss.active = false;
                    --n_active;
                    pending_saves.push_back(b);
                    done = true;
                }
            }
            alive[(size_t) i] = !done;
            if (!done) sl.x = pk[a];
        }
        std::fflush(stdout);
        E.commit_rows(gr.data(), keep.data(), S);
        E.ple_keep_rows(gr.data(), row0.data(), keep.data(), S, prev);
        E.count_kept(row0.data(), keep.data(), S);
        for (int i = 0; i < S; ++i) E.df_push_rows(act[(size_t) i], row0[(size_t) i], p_at[(size_t) i], keep[(size_t) i]);
        CK(cudaStreamSynchronize(E.st));
        note_window(R, ms_since(tw));
        static const bool log = std::getenv("SAGUARO_Q36_DFLASH_LOG") || std::getenv("SAGUARO_Q36_MTP_BATCH_LOG");
        if (log && dfw_windows % 64 == 0)
            std::fprintf(stderr, "saguaro batch: %lld drafting windows (%lld plain, DFlash2), %lld of %lld drafts accepted, a block %.2f ms; "
                         "window ms by rows: %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n", dfw_windows, dfw_plain, dfw_accepted, dfw_offered,
                         df_blk_ms, win_ms[1], win_ms[2], win_ms[3], win_ms[4], win_ms[5], win_ms[6], win_ms[7], win_ms[8]);
    }
