# host-sigterm-142 report
Problem: SIGTERM was blocked and taken by one watcher into HostLoop::quit(),
but a prompt read ran as one synchronous prefill: NemoChonk's host chunk is
four passes, so a 1,941-token P40 read (364 s) ignored the stop until it ended.
Fix (step 1, 159f8e996e): quit() sets the model's stop flag; prefill checks it
between passes and returns Status::stopped with the passes done; read_ended
feeds only those tokens and ends the row as a cancel, so the exit save runs.
Files: include/saguaro/model/model.hpp, runtime/sched (host_loop.hpp/cpp),
models/nemochonk/model (nc_model.hpp/cpp), app/model_host/tests/host_loop_test.cpp.
Step 2 (84b8faf0f3): no second signal path; the decode side already cancels
at the next step through drain(), and the test now proves one step, then stop.
Tests run (CPU only, host + device seats): host_loop_test passes; the new
piece-wise read test fails without the stop flag (all pieces run, nothing kept).
Builds: host_loop_test and saguaro-model-toy link; an end-to-end SIGTERM probe
on toy-slow exits rc=0 in 0.07 s with the chat saved; nc_model.cpp passes the
HIP -fsyntax-only check (gfx1201, the syntax toolchain).
Left to the manager (GPU): NemoChonk on the P40 / a fast card - SIGTERM
mid-read should end at the next pass and keep the passes done; Glimmer beside reads.
Open: client cancels (bstop) still wait for the current prefill chunk; only
quit() raises the stop flag, as the plan scopes.
