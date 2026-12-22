# Saguaro 1.4.0

1.4 is the rework: a memory runtime that grows conversations instead of refusing them, one settings schema
(`config/settings.toml`), and over-allocation reported as a warning instead of a refusal.

- **The memory runtime.** At load a planner works out what the configured context and parallel count need on each
  card and in host RAM, and reports it: need against have per device, and - when the machine is short - the context
  the machine can really hold. It warns; it does not refuse a load. Every engine allocation is booked to an owner
  (weights, experts, K/V, scratch, reserves) in one ledger, and the Metrics page reads it. A conversation that needs
  more memory grows through one admission-and-give-way path: it waits for memory with heartbeats instead of ending,
  the other holders (the expert cache, idle conversations) give way in rank order, and what was given comes back
  afterwards. A memory refusal is the last resort, reported only when nothing could make the request viable. A config
  that asks for more memory than the box has is reported with the numbers - what is short, and the context the
  machine holds - and the load goes on. `force_config` is gone: over-allocation is reported, never forced.
- **settings.toml: one settings schema.** Every user setting has a typed key in `config/settings.toml`: type,
  default, range, the rule it serves, and the old flag or config key it replaces. Your values go in your model
  config's `"settings"` block; an unknown or invalid key stops the load and names the key and the rule. The old
  flags and config keys keep working, and a start that uses one prints one line naming the key that replaces it
  (the full table is in [docs/UPGRADING-1.4.md](UPGRADING-1.4.md)). No setting comes from the environment any more.
- **NemoChonk Nano on the new model host.** NemoChonk Nano (95B-A7B, MXFP4) is the first family on the new model
  host: the setup offers the published files (pinned by revision and sha256, never re-quantized), the server runs it
  with the family's chat template and tokenizer, and it places itself over the cards it finds - on 4 x T4 the layers
  split over the two socket pairs, each stage's projections cut between the two cards of its P2P pair and the
  experts shared between them, every expert in VRAM. Up to 1M context (the sparse-attention K/V past the VRAM window
  lives in host RAM). Measured on 4 x T4: one chat decodes 19.9 tokens/s, a 512-token prompt reads at 143 tokens/s;
  logits match llama.cpp's at KL 0.0037, top-1 97.9 % over 2K positions. Decode speed is still being worked on.
- **Holding your GPUs for other work.** `./saguaro.sh --hold-cards "<reason>" [--cards 0,1] [--for 2h | --until
  HH:MM] [--who NAME]` (`--hold-status`, `--release-cards`) keeps Saguaro off the cards: while the hold lasts every
  start that would use a held card refuses before it touches a GPU - one line on stderr, exit 75 - so behind
  llama-swap a load fails at once instead of filling cards another job is using. Each hold is its own file, no hold
  lasts past 24 h, and `tools/card_hold.py guard -- CMD` puts the same hold in front of non-Saguaro starts.
- **The Mac: repeatable drafting, and reply tokens at the right positions.** With `--vision` and parallel chats, reply
  tokens were at the wrong positions since 1.3.4, and the Metal drafter read its K and V mid-write: Metal now uses the
  per-slot positions and the held-back indexer keys CUDA's windows use and writes the drafter's cells behind a
  barrier, so drafted text matched the undrafted text on 54 of 54 checks over 5 fresh starts. MTP drafting stays on by
  default on the Mac, as on CUDA and HIP.

## Before you update

1. **Back up the session folder.** The saved conversations live in the install's session folder
   (`var/models/<model>/sessions`, `--session-dir`). Copy it aside before you update - a rollback to 1.3.x (the
   next item) can leave you without the conversations you had.
2. **A config identity change keeps saved conversations aside instead of deleting them; a rollback to 1.3.x does
   not.** Every save is bound to the model and config that wrote it. When a 1.4.0 start's identity differs -
   dropping `--mtp`, changing the model or the config, an older 1.4 build - it moves the saves that no longer match
   to `<session-dir>/foreign/<identity>/` (a rename, no copy; one line says how many and what changed), and a later
   start with that identity again moves them back and restores from them. The kept-aside area is capped by age
   (14 days by default) and size (the folder's own cap by default), oldest first. 1.3.x has no kept-aside area: a
   rollback to it removes at its next start every save it cannot match.
3. **Mac: conversations saved by an older Mac build are not continued.** The Metal position fix above gives what the
   Mac engine writes a new identity: saves from a build without the fix hold the wrong positions, so 1.4.0 leaves
   them where they are - not continued, not restored, not moved to `foreign/`, not counted toward the folder's cap,
   one start line names them; the folder is safe to clear by hand (its newer saves go too). CUDA, HIP and their saved conversations are unchanged.
4. **Card holds need `/run/saguaro` on Linux, made once as root.** The holds live in `/run/saguaro/cards.hold.d`
   once root has made `/run/saguaro`; the setup does that when it runs as root, and otherwise prints the step - a
   line `d /run/saguaro 1777 root root -` in `/etc/tmpfiles.d/saguaro.conf`, then
   `sudo systemd-tmpfiles --create /etc/tmpfiles.d/saguaro.conf`. Until then they are in `/tmp/saguaro/cards.hold.d`,
   where only your own holds and root's count. ([docs/USING.md](USING.md#holding-your-gpus-for-other-work))
5. **llama-swap users: guard the profiles that touch the cards.** `tools/card_hold.py guard` runs a command only
   when no hold covers its cards, and otherwise exits 75 with the hold's line. The profile's command becomes:

       /bin/sh -c "exec python3 /path/to/saguaro/tools/card_hold.py guard --cards 3 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 llama-server ..."

   (`--cards` names the GPUs; `--config X` takes them from a Saguaro config; with neither it reads
   `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`.)

## Rolling back

```
./saguaro.sh --update --ref v1.3.13
```

then restart the server - the update moves the checkout to the ref, rebuilds the engines and migrates the configs,
but never starts a server (the supervisor restarts it). The migrated configs stay as the update left them, their
`.bak` copies beside them to restore from. What it costs: the saved conversations. 1.3.x removes at its next start
the saves that do not match the identity it computes - on the Mac that is every save 1.4.0 wrote (the position
fix's epoch is part of 1.4.0's identity); the same rule removes any save of another identity, and 1.3.x does not look in `foreign/` (item 2
above). Back the session folder up before you update.

## Known differences

- **Greedy text is not byte-identical to 1.3.x on every architecture.** Every cause found is rounding-level - the
  class the release's accuracy gates carry, not a quality change - and they are, per architecture. **P40 (sm_61):**
  the grouped expert kernel answers in the per-entry kernels' own summation order now, where 1.3.x answered in the
  reporter's order (`p40_expert = true` restores the pre-1.4 values of some of those calls), and 1.4's memory
  runtime measures pressure and paces give-back differently from 1.3.13's path, so on a host with an expert RAM tier
  the experts' residency at answer time can settle differently - again rounding-level. **Mac (Metal):** 1.3.x wrote
  MTP drafting on by default and its Metal drafter carried a NextN-path race that moved the greedy answer from one
  fresh start to the next, and with `--vision` its reply tokens sat at the wrong positions since 1.3.4; 1.4.0 fixes
  both and still drafts by default, so its answers differ from 1.3.x's by design and its drafted text equals its
  undrafted text on the checks run. **T4 (sm_75) and RX 9070 XT (gfx1201):** no cause found in the tree - a divergence seen on
  those hosts is unexplained and owed the card checks. And a config still setting one of the env names the settings
  conversion made dead (1.3.11's eighteen switches, plus the memory-runtime names 1.4 dropped) resolves to the store
  default: 1.3.13 honoured the name, 1.4 ignores it.
- **Turbo is the one lossy mode, with declared options.** The model config declares availability and level
  (`settings.turbo`); a chat opts in with the page's per-chat Turbo button (chats start off) or a request's own
  `turbo` field, and the config's level is the ceiling a request runs at, never a floor. Every Turbo reply carries
  its level, and Turbo's caches are mode-tagged - they never serve an exact chat, and the reverse.

The full upgrade list - every old name and its new one - is
[docs/UPGRADING-1.4.md](UPGRADING-1.4.md); the changelog entry is in [CHANGELOG.md](../CHANGELOG.md).
