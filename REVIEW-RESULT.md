# CARD RESULT (manager, mangonel 4x Tesla T4, 12-02 03:35 PST) - FIX-FIRST: the fix does not hold on the card

FIX-FIRST

Built saguaro-ling from this branch (6b54a52db, + dev's add_profile fix dc60f6de7 so the server starts it), ran the
setup's own config (Ling-3.2-air Maya-S IQ2_XXS, --max-context 131072, --kv fp16, --gpus 0,1,2,3, --drafting auto):
  ling elastic: CUDA3 state/KV reserved as address space (0.30 GiB at 131072 ctx) ...   <- unchanged
  ling elastic: CUDA3 could not map a context-cache granule at +452984832                <- was +301989888
  saguaro ling: could not back the drafter's context-cache start span
(full log: CARD-engine-20261202-0335.log). The drafter span moved 144 MiB further out but the reservation the log
reports is the same 0.30 GiB, so either the reservation size you changed is not the one this load path uses, or the
log prints the pre-fix figure. Trace the exact reservation the failing kv_grow/map call uses on CUDA3 (print its
size and the span's [start,end) at the failure), make the size cover trunk + drafter for EVERY card (CUDA3 is the
last layer-split stage, where the drafter lives), and add a CPU test that reproduces this card's numbers
(131072 ctx, f16, 4-way split, the drafter on the last stage). Without drafting (--drafting off) the same load works
and answers (rerun 4, 02:51). 1.2.6 ships Ling with drafting off by default; this fix goes to 1.2.7. No GPU here.
