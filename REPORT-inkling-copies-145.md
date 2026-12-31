# inkling-copies-145
Done: 1 (copies with family ik2, pictures per copy), 2 (a saguaro-ik2 config with --tp 2 and 2n cards becomes n copies), 3 (setup), 4a (FP8 K/V, the largest context that fits). 4b is the next job (inkling-pair-window-145); its short design is docs/design/INKLING-PAIR-WINDOW-145.md.
- Setup: four or more cards of the 16 GB class are offered as pairs first (`families/ik2.py` copies_cards, `saguaro.py` ik2_copies_pairs: same socket first, odd cards pair with each other). One config
  `saguaro-inkling-2-mini-ud-q4_k_xl.json`, model name `Inkling-2-Mini-UD-Q4_K_XL`, engine saguaro-model, layout tp2, `copies`, parallel 2 per pair, chunk 2048, no drafter. One card / one pair: unchanged.
- Context: pair_context counts the whole K/V of every parallel chat, as the engine books it: 131072 on 16 GB pairs with 2 chats, 262144 with 1.
- A chat moving between copies (step 1's "say which"): it stays on its copy and is read again. `copies_move` is OFF by default and is not to be turned on before two faults are fixed - a copy busy with one
  long read writes the chat out so slowly that the request loses MOVE_WAIT_S and stays, every turn again, and the disk speed learned from the moves is wrong in both directions; it showed no gain on 4 T4s
  (12-25) (serve/host_copies.py:19-23). A tp2 chat's state (K/V, convs, draft records) is one pair's: the move would be a state transfer, and until those two faults are fixed the rule reads the prompt on
  the copy the chat lands on. Each copy still has its own session folder (<session_dir>/copy-<k>), so a saved chat is one file's rename when a move one day lands.
- FP8 K/V quality against f16 (4a's "say what is known"): with `SAGUARO_IK2_KV=fp8`, against `ref/inkling2.py` (float64) over the same GGUF, 5 of 48 top-1 tokens differ and the KL mean is 8.3e-3 (vs 8.5e-4
  at f16, where every top-1 token is the same) - Inkling's router is full of near-ties, and FP8's 1.5% error in layer 0's attention output already changes 7 tokens' experts there, so FP16 is the engine's
  default (docs/INKLING2.md:217-220). The copies' config deliberately overrides to FP8 for memory: half the K/V bytes a token (~8 KB) is what makes 131072 with 2 chats fit a 16 GB pair at all (262144 with 2
  is the 4.00 GiB the engine refused on the cards). The trade is quality for context; the KL check of FP8 against f16 on the cards is owed (below).
- `host_missing`: a picture file without its reader is said before the load (Glimmer, Inkling).
Cards, 12-30 18:55 (manager): 1 chat 68, 2 chats 127, 4 chats 137 tok/s; pictures right in each copy; restart with chats restored. Config by hand, the same values as the setup now writes.
Not done / open: 1M on a pair (inkling-pair-window-145, design above); the engine books every chat's full context although K/V grows as used; KL of FP8 against f16; the setup's own config has not run on cards
yet; AMD and a mixed set of cards take the one / two card layouts.
The exact card test (the plan's, with commands - the manager's, on the beta install, mangonel, all four cards as two separate pairs, never one layer over four):
1. Production off the cards first (mangonel's steps: hold the agents, unload the production model through llama-swap - docs/RELEASE-CHECKS.md), then build saguaro-model with the ik2 host
   (`cmake -B build -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc . && cmake --build build --target saguaro-model -j 6`; the -DSAGUARO_HOST_IK2=ON wiring is pre-existing,
   CMakeLists.txt:158-169 - every non-Apple build carries it).
2. load - one server, one config, one model name: `python -m serve.server --config saguaro-inkling-2-mini-ud-q4_k_xl.json --port 8080` (the setup's own config, or the 12-30 18:55 hand config - same values:
   max_context 131072, chunk 2048, `SAGUARO_IK2_KV=fp8`, parallel 2, `copies [[0, 1], [2, 3]]`, mmproj + vision_exe named). This item doubles as "the setup's own config has not run on cards yet".
3. 1, 2, 4 chats: `python chat.py --port 8080` in 1 / 2 / 4 terminals (or one curl each - docs/USING.md); tok/s from the server's own figures (`./saguaro.sh monitor`, or /metrics).
4. old engine beside it for the same prompts: the one-pair config on another port (`python -m serve.server --config <the one-pair ik2 config> --port 8081` - the old engine, build/saguaro-ik2, on cards 2,3),
   then the same prompts to both ports and the answers compared.
5. 30K read: a ~30K-token prompt through /v1/chat/completions (chat.py or curl); the first token's time is the read.
6. picture in each copy: `/image <path>` in chat.py on two chats at once (one lands on each copy) - both answer with the picture.
7. restart with chats restored: stop the server, start it again, the same chats answer with their history. Note (REVIEW-RESULT O1): the setup's copies config writes no "session_dir" today, so this item needs
   one in the config (or a follow-up that writes it) - the 12-30 18:55 run had it.
8. a 256K chat with a second one coming in, the early fact recalled: chat A reads a ~256K-token document and asks for an early fact; while A answers, chat B starts - A's fact comes back right (the copies' rows
   share the room: K/V grows as used).
9. 1M once inkling-pair-window-145 is in (the pair's K/V window - docs/design/INKLING-PAIR-WINDOW-145.md).
10. the owed KL of FP8 against f16 (REVIEW-RESULT O3): the same prompts with `SAGUARO_IK2_KV=f16` and `=fp8`, the answers compared (the model's 48-token check against ref/inkling2.py is docs/INKLING2.md
    section 6.1's; on the cards it is the two runs' answers).
Tests: tools.test_setup_ik2, test_setup_all_gpus, test_setup_menus, test_setup_glimmer, tools.test_setup_plan, tools.test_setup_dash, tools.test_setup_matrix144, serve.test_host_copies, serve.test_ik2_host,
serve.test_ik2_pictures, serve.test_two_chats_default.