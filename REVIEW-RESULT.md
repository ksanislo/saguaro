# CARD RESULT (manager, RX 9070 XT, 12-02 17:25-17:32 MST) - FIX-FIRST: no save when a conversation is displaced with streaming/drafter on

FIX-FIRST

Test (both runs: Hy4-Flash Maya-S IQ2_S, --max-context 32768, HY4_SLOT_DIR set, this branch built for HIP): a 3,000-token turn,
then an unrelated short chat (displaces it), then a server restart, then the first conversation continued.
- WITH `--kv-streaming on --mtp` (ref/card-rch5-*.log): NO save when the short chat displaced it - "0 saved conversation(s)"
  after the restart, turn 2 read everything (cached_tokens 0). The only save is at the second shutdown ("saved a conversation
  of 3073 tokens (0.15 GB)"), so the save-at-exit path works and the save-on-displacement path does not.
- CONTROL `--kv-streaming off --drafting off` (ref/card-rch5c-*.log): the displacement saves it, the restart reads it back
  ("read back a saved conversation of 3005 tokens in 0.0 s").
So the gap is the displacement save under streaming and/or the drafter. Find which of the two blocks it (the conditions on
the slot-save call where a new conversation replaces the cached one, src/hy4/hy4_main.cpp ~762/985 and the serve loop),
cover both, and add a CPU test for the decision. No GPU here; the manager re-runs the card.
