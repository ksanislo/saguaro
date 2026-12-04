Qwen4 grows up: a context that costs only what a conversation uses (int8 K/V, the older part in RAM, up to 1M), a
split across several GPUs, saved conversations with pause, and drafting while several chats answer at once.

**Qwen4-35B-A3B**
- **K/V on demand, int8:** the attention cache is int8 (a scale per 64 values, ~15 KB a position instead of ~46 KB)
  and is backed as a conversation fills - nothing is set aside at load any more. Past 32K the newest 32768 positions
  stay on the card and the rest lives in pinned RAM; the sparse attention reads the older blocks it selects into a
  slot pool on the card (the same bytes, the same answer). The setup now recommends the largest of 1M / 512K / 256K
  your card and RAM serve (1M on one T4 with 64 GB of RAM), and judges the quant with that in mind: a 16 GB card with
  32 GB of RAM now gets UD-IQ3_XXS.
- **Several GPUs:** the 35B splits its layers across the cards (`--split-gpus N`): every card of a box of matching
  ones, on mixed cards the fewest that hold its experts; each card keeps its own layers' hottest experts and K/V,
  several conversations answer at once across the split. Measured on 4 T4s with clocks locked (UD-Q4_K_XL): 1 card
  33.3 tok/s alone / 54.6 two chats, 2 cards 46.1 / 81.0, 4 cards 47.8 / 83.7. The setup tells T4 owners to lock
  their clocks for any layer split.
- **Saved conversations:** every turn is saved to disk in the background, a displaced conversation parks in RAM, and
  the next turn goes on from where its conversation stands (or its turn-boundary restore point) - after a restart
  too. Pause and priority from the server stop an answer or a prompt read where it is and keep it.
- **Drafting beside other chats:** up to 4 conversations decoding together draft with the MTP block in one verify
  window, each keeping its own accepted drafts (the answers are the ones without drafts); drafts per window follow
  the measured cost. On AMD drafting stays off for now (it still hangs on gfx1201); not while split.
- **Engine fixes:** the MTP block's experts off MMQ no longer turn MMQ off for the main layers.
