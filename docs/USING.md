# Using it

Back to the [README](../README.md).

- **In the browser:** chat (kept in your browser, with search, pins and folders, per-chat instructions and
  thinking level, edit and regenerate, HTML previews), a live **Monitor** of the model and your hardware (down to
  what fills each GPU's memory), a context size and port you can change in Settings, and **Models**: every model
  set up on this machine, switching to another (Saguaro starts again with it) and each one's engine settings
  (context, GPUs, drafting, images, memory), saved into its `saguaro-<model>.json`.
- **Saved:** the sidebar's Saved line adds up what the model's own API (Qwen's, Thinking Machines', DeepSeek's,
  Z.ai's, MiniMax's or Tencent's) would have charged for the same tokens - the prompt Saguaro reuses from its cache
  at the API's cached price, DeepSeek's peak hours at its peak price - kept per model in `token-savings.json`. The
  prices ride with Saguaro (no network at default), and **Settings › Savings** can refresh them once a day from
  OpenRouter's public list - that sends nothing about you - or set any price of your own
  ([SETTINGS.md](SETTINGS.md#live-api-prices-live_prices-saguaro_live_prices---off-by-default)).
- **Your apps and coding agents:** an OpenAI-compatible API at `http://127.0.0.1:8080/v1`, and Anthropic's at
  `http://127.0.0.1:8080/v1/messages` (Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`). Tool calls are
  streamed as the model writes them, and a long prompt's reading progress too when a request asks for it
  (`"return_progress": true`). A web page served from another address can call it too once you allow its address
  (`"cors_origins"`, [SETUP.md](SETUP.md#web-pages-on-another-address)).
- **Priority:** an API request can ask to run ahead of, or behind, the others - `"priority": "high" | "normal" |
  "low"` or the `X-Saguaro-Priority` header - so a person's question steps an agent's long answer aside at its next
  token and continues from exactly where it stopped. An `api_key` entry can also be an object that gives a key its
  own default level and a ceiling it cannot pass - `{"key": "...", "priority": "low", "max_priority": "low", "name":
  "agents"}` - so you hand an agent a low, capped key while your own key stays normal. The Monitor shows each
  request's level and, where its key has one, the key's name (never the key itself). And a conversation you are
  watching gets its own level from the page: the `H` / `N` / `L` control on the Monitor's Conversations row or in
  the chat's header beats what its requests ask, for its next turns - a request still waiting moves in the queue
  at once, an answer being written takes it at its next pause point or from its next turn where the engine cannot
  pause - and a key may not raise a conversation above its own ceiling. Details:
  [SETTINGS.md](SETTINGS.md).
- **Responses API:** `/v1/responses` supports text/image conversations, streaming, function tool calls,
  schema-validated output, background tasks with cancellation/replay, and optional shared in-memory history
  (`store:true`, `previous_response_id`). Responses are not stored by default. Options and limits:
  [RESPONSES.md](RESPONSES.md).
- **Thinking:** Off, Low, High or Max in Settings or per request; each model starts at its card's default.
- **Pictures:** attach one in the chat, or send image parts through either API.
- **From another device:** `./saguaro.sh --setup --host 0.0.0.0 --api-key <secret>`. Always set a key.
- **Tuning:** `./saguaro.sh --calibrate` tunes the engine to your hardware in 10-15 minutes. Every setting:
  [SETTINGS.md](SETTINGS.md).
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**Each model's own options** - GLM-5.3-Flash's several requests at once (`--parallel`), long contexts and DFlash2
  drafter; DeepSeek's kept conversations, expert loading and Engram read-ahead; MiniMax's thinking levels:
  [MODELS.md](MODELS.md).
