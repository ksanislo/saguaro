# Something went wrong?

Back to the [README](../README.md). The README's fixes, in full.

Run **`./saguaro.sh --report`** (Windows: `START-SAGUARO.bat --report`) right after a slow answer or an error,
and attach the `saguaro-report.txt` it writes to a
[GitHub issue](https://github.com/ksanislo/saguaro/issues). It holds your hardware, your setup and the engine's
speed lines; nothing is sent anywhere by itself. The engine's own log is `saguaro-<model>.log` in the Saguaro folder.

- **The build stops** ("nvcc ... cannot build for these GPUs", "unsupported GNU version", or
  `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h` missing): [SETUP.md](SETUP.md#if-the-build-fails) has
  the fix for each.
- **Slow, with the SSD busy all the time:** not enough free RAM for the experts. Close programs or add RAM.
- **Windows: answers suddenly several times slower:** the card is too full and Windows moves GPU memory to RAM.
  Leave more of it free: `START-SAGUARO.bat --setup --vram-reserve-mib 2048`
  ([the expert pool's size](SETTINGS.md#the-expert-pools-size)).
- **Windows on a Strix Halo / Gorgon Halo: other programs run out of memory, or the setup warns about the page
  file:** set the page file to the size the setup prints ([AMD_SAGUARO.md](AMD_SAGUARO.md)).
- **The download stopped:** run `./saguaro.sh` again; it continues where it stopped.
- **Port 8080 is in use:** Saguaro is already running, or `--port 8081` starts another one. Settings > Port moves
  Saguaro to another port for good (it starts again there).
