# FUTURE-IMPROVEMENTS

Things kept in the tree that have not paid on the cards here - written down with the numbers, so the next
trial starts from them instead of re-deriving why a switch changed nothing.

## SAGUARO_DS4_READ_GROUP: the DS4 read grouping may win on other cards (X14 / X14b, default off)

What it is: the single-GPU layer-major long read (one card holding every layer, a run of >= 2 chunks,
`run_dev_layers` / `lm_begin` in `src/ds4/ds4_model.cu`) can run its chunks in groups:
`SAGUARO_DS4_READ_GROUP=<chunks>` - one group's layer-major pass at a time, one expert upload serving the
group's chunks, one group's activations held in host RAM. Less RAM held and a smaller layer-cache working set,
at the cost of streaming each layer's experts once per group instead of once a run
(`src/ds4/ds4_read_group.hpp`, `tests/ds4_read_group_test.cpp`).

The 12-03 card trial, 32K reads, `SAGUARO_DS4_READ_GROUP=2` vs off:

    4x T4        59.7 / 60.1 s   vs   59.6 - 60.7 s    - no change
    RX 9070 XT   26.4 / 25.3 s   vs   25.0 - 26.6 s    - no change

Why, and what X14b's first-read INFO line proves (`rg_note` in `lm_begin`, printed once per process):

* The 4x T4 trial could not have run the switch at all: the model sits on four cards, and layer-major - where
  the grouping lives - requires the single device holding every layer (`devs.size() == 1` in `lm_begin`). The
  INFO line there prints "off: this read runs the multi-card pipeline (4 devices) ...": the trial measured the
  pipeline, which the switch cannot reach.
* On the single-card RX 9070 XT the line now names which of the two cases it was: layer-major ran its
  all-chunks pass and host RAM was not the constraint - grouping then only trades RAM that was not needed for
  more layer passes, and flat time is the expected result - or the read never went layer-major anyway: the
  "(nk - lm_passes) * file_b <= moved" gate or the layer cache (under one layer's experts) says so, and the
  line prints the rule with its numbers.

When it can pay on a single card, still untested on cards: a read where the all-chunks layer-major pass does
not fit host RAM - the grouping is then the difference between layer-major and the chunk-major fallback that
re-streams every layer once a chunk - or a card/file combination where re-streamed expert bytes, not compute,
set the read's pace. The GPU items of `REPORT-x14-chunk-activations-ram.md` (build sm_75 / sm_61 / gfx1201;
grouped logits bit-identical to the OFF layer-major run; host RAM held ~g / nk) stand as the trial.

Reaching further: the multi-card pipeline (read helper, streamed experts) cannot use this grouping today -
see the header note in `src/ds4/ds4_read_group.hpp`; per-card layer-major micro-batches over a chunk group
would be a new engine path, not a switch.
