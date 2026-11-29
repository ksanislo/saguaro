// serve/web/monitor.js - the Monitor: the model's speed and what it is doing now, where its experts live, what fills each
// GPU, the hardware, and the recent requests - all from the server's /metrics (every second) and the engine's STAT lines.
import {html, useState} from "./preact.js";
import {GIB, ago, agoShort, clock, compact, ctxfmt, fmt, gb, isPhone, kfmt, mbps, modelLabel, store} from "./lib.js";
import {S, copyText, emit, toast} from "./state.js";
import {turboBadge} from "./turbo-core.js";
import {fetchReport, loadNow, reqAll, speculationView, tierShares, waking} from "./server.js";
import {newChat} from "./chats.js";
import {setSide, status} from "./sidebar.js";
import {Icon} from "./ui.js";

// ------------------------------------------------------------------ a sparkline (nothing drawn when idle: all zeros)
function sparkPath(values, max) {
  const v = (values || []).map((x) => (x == null ? 0 : x));
  if (v.length < 2 || v.every((x) => x === 0)) return null;
  const top = Math.max(max || 0, ...v, 1e-9);
  const d = v.map((x, i) => `${i ? "L" : "M"}${((i / (v.length - 1)) * 100).toFixed(2)},${(30 - (x / top) * 26).toFixed(2)}`).join("");
  return {line: d, area: `${d}L100,32L0,32Z`};
}
const Spark = ({values, max, tone = "", cls = ""}) => {
  const p = sparkPath(values, max);
  return html`<svg class=${`spark ${cls}`} data-tone=${tone} viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
    ${p ? html`<path class="spark__area" d=${p.area}/><path class="spark__line" d=${p.line} vector-effect="non-scaling-stroke"/>` : null}</svg>`;
};
const Num = ({v, unit}) => html`<span class="stat__value">${v == null ? "–" : v}${v != null && unit ? html`<small>${unit}</small>` : null}</span>`;
// the state badge of a live row (Monitor redesign 3): always the same 84px slot (css .badge.st), so the word
// inside - Thinking, Writing, Reading, Queued, Idle, Paused - never moves the row's columns
const StateBadge = ({tone, text, title}) => html`<span class=${`badge badge--${tone} st`} title=${title}><i class="badge__dot"></i><span class="badge__t">${text}</span></span>`;
// a chat that stepped aside for a request above it (R122) reads "Paused" where its own state would stand
// (ADDENDUM 2; the idle rule's own seconds are the server's setting, so the tooltip leaves N out)
const PAUSED_TIP = "paused for a normal request · resumes after the model goes idle";
const pausedBadge = (c) => (c.paused_for_priority ? ["warn", "Paused", PAUSED_TIP] : null);
// the priority badge (ADDENDUM 1): H / N / L in one narrow fixed slot - the letter never moves the column.
// Data: requests[].priority and live.priority; the conversation rows show "–" until the server carries a
// per-conversation priority (task f1), so the slot is there and empty rather than the column coming and going.
const PRIO = {high: ["high", "H", "high priority: it steps longer answers aside and runs first"],
              normal: ["normal", "N", "normal priority"],
              low: ["low", "L", "low priority: it waits its turn behind the others"]};
export const priorityTag = (p) => PRIO[p] || null;
const PrioBadge = ({p}) => { const x = priorityTag(p);
  return x ? html`<span class=${`prio prio--${x[0]}`} title=${x[2]}>${x[1]}</span>` : html`<span class="muted">–</span>`; };
// the flags column (ADDENDUM 3): up to three small icons with tooltips - Turbo, images, tool calls (with their
// count), a loop guard that tripped, drafting off, a thinking level - from whatever of those fields the row
// carries; the column keeps its width whatever is set.  Pure: a page-logic test can run it.
export function flagList(x) {
  if (!x) return [];
  const out = [];
  const tb = turboBadge(x.turbo);
  if (tb) out.push({icon: "bolt", cls: "is-warn", tip: `Turbo (this request): ${tb}`});
  if (x.images) out.push({icon: "image", tip: `the prompt carried ${fmt(+x.images || 1)} image${+x.images === 1 ? "" : "s"}`});
  const tools = +((x.tool_calls != null ? x.tool_calls : x.tools) || 0);
  if (tools > 0) out.push({icon: "tool", n: fmt(tools), tip: `${fmt(tools)} tool call${tools === 1 ? "" : "s"}`});
  if (x.loop_guard) {
    const what = Array.isArray(x.loop_guard) ? x.loop_guard.join(" · ") : String(x.loop_guard);
    out.push({icon: "warning", cls: "is-warn", tip: `Loop guard: ${what}`});
  }
  if (x.spec_off) out.push({icon: "layers", tip: "drafting off: every token from a full model step"});
  if (typeof x.thinking === "string" && x.thinking !== "none") out.push({icon: "thinking", tip: `thinking: ${x.thinking}`});
  return out.slice(0, 3);   // (up to three, whatever is set)
}
const FlagsCell = ({x}) => { const f = flagList(x);
  return f.length ? html`<span class="flags">${f.map((y) => html`<span class=${`flag${y.cls ? ` ${y.cls}` : ""}`}
    title=${y.tip}><${Icon} name=${y.icon}/>${y.n ? html`<b>${y.n}</b>` : null}</span>`)}</span>` : html`<span class="muted">–</span>`; };
// the Turbo a request ran with (PLAN-turbo-live): its options are a flags-column icon with the tooltip
// (the TurboBadge pill this replaces came and went with the answer and moved the status cell; flagList
// carries the same text now)

// ------------------------------------------------------------------ problems worth a line at the top
function Banners({m}) {
  const out = [];
  const rl = m.reload;
  if (rl && (rl.state === "waiting" || rl.state === "running")) {
    out.push(["info", `Reloading the model with a ${ctxfmt(rl.to)} context${rl.state === "waiting" ? ", after the answer being written" : ""}. Requests wait until it is back.`]);
  } else if (rl && rl.state === "failed" && rl.ended && Date.now() / 1000 - rl.ended < 600) {
    out.push(["danger", `The context change did not work: ${rl.error || "the engine did not start"}. It runs with ${ctxfmt(rl.context)} again.`]);
  }
  const eng = m.engine || {};
  if (eng.gpu_commit_capped_gb > 0) {   // (DeepSeek on a Windows APU: the page file kept experts off the GPU)
    out.push(["warn", `${fmt(eng.gpu_commit_capped_gb)} GB of experts stay off the GPU: Windows' page file is too small to hold them there. A page file of ${fmt(eng.pagefile_hint_gb)} GB keeps them on the GPU (System > About > Advanced system settings > Performance > Advanced > Virtual memory), then restart Saguaro.`]);
  }
  const gpus = (m.hardware || {}).gpus || [{index: null, temp: (m.hardware || {}).gpu_temp}];
  for (const g of gpus) {
    if (g.temp != null && g.temp >= 87) out.push(["warn", `${g.index == null ? "The GPU" : `GPU ${g.index}`} is at ${fmt(g.temp)} °C: it may slow itself down to cool off.`]);
  }
  // the GPU card's restart advice (memory the expert pool could have at the next start) lives here (PROPOSAL
  // change 5: notes and advice go to the tooltip or Banners - this is the slot for it), not under the rows
  const adv = gpuAdvice(m.engine || {}, m.gpu_map);
  if (adv) out.push(["info", adv]);
  if (!out.length) return null;
  return html`<div class="banners">${out.map(([k, t]) => html`<div class=${`callout callout--${k}`} role=${k === "danger" ? "alert" : "status"}>
    <${Icon} name=${k === "info" ? "info" : k === "danger" ? "error" : "warning"} sm/><span>${t}</span></div>`)}</div>`;
}

// ------------------------------------------------------------------ the speed, and what is happening now
// The fixed Throughput card (PLAN-m1-monitor-numbers 2): the labels never change ("Decode · tok/s" - the unit sits in
// the label, so the big figure needs nothing after it), and under each number one fixed-height sub-line of one
// template: Decode "{n} chats · peak {x} · all chats {y}" / "last {z} · peak {x} · all chats {y}", Prefill
// "{n} chats · peak {x}" / "last {z} · peak {x}". A value that does not apply is a "–" in its own slot; nothing here
// ever wraps, grows or changes its wording with the state. The state wording lives in the header pill and the Now
// card; a mostly-cached read's stage and done/new sit on its row there (the U5 read heartbeat).
function Throughput({m}) {
  const live = m.live || {}, h = m.history || {}, last = (m.requests || [])[0], eng = m.engine || {}, tn = m.tiers && m.tiers.now;
  const gen = live.state === "generating";
  const many = live.active > 1;                  // several answers at once (--parallel): their total, the graph's newest point
  const speed = many ? (h.tok_s || []).at(-1) : gen ? live.tok_s : last ? last.decode_tok_s : null;
  // prefill: live is the engine's TOTAL over the prompt tokens read now (not the reused prefix), every chat reading;
  // a read mostly staging its K/V from RAM has no rate yet: the slot shows "–" (U5 read heartbeat, live.read_states)
  const readingN = live.reading_n || 0;
  const rstates = live.read_states || [];
  const rReused = rstates.reduce((s, r) => s + (r.reused || 0), 0);
  const rNew = rstates.reduce((s, r) => s + (r.new || 0), 0);
  const rStaging = rstates.some((r) => r.stage === "stage");
  const mostlyCached = rstates.length > 0 && rReused > rNew;
  const prefill = readingN ? (mostlyCached && (rStaging || !live.prefill_tok_s) ? null : (live.prefill_tok_s || 0)) : null;
  const fresh = tn && tn.time && Date.now() / 1000 - tn.time <= 30;
  const ms = gen && tn && tn.ms_tok ? tn.ms_tok : speed ? 1000 / speed : null;
  const hit = fresh && tn.vram_hit != null ? 100 * tn.vram_hit : last && last.hit_rate != null ? 100 * last.hit_rate : null;
  const a = sparkPath(h.tok_s), b = sparkPath(h.prefill_tok_s);
  // (the drafters on, and the share of their drafts the model kept: live from the engine's STAT lines, else the last answer's)
  const spec = speculationView(m);
  // P124v: the highest ONE ANSWER's / ONE READ's speed since Saguaro started (the server's peak_decode /
  // peak_prefill: a live reading or a finished answer's own figures, 5 s and PEAK_MIN tokens or more), with the
  // separate engine-total peaks (peak_decode_engine / peak_prefill_engine: the summed rate over several chats
  // at once) in the tooltip as what they are - a reference, not a second headline.  Ken (11-26): the old figures
  // added several chats up (94.7 tok/s over two answers of ~64) and counted a restored prefix as read
  // (171,860 tok/s for tokens the engine never read).
  const peak = m.totals && m.totals.peak_decode, ppeak = m.totals && m.totals.peak_prefill;
  const epeak = m.totals && m.totals.peak_decode_engine, eppeak = m.totals && m.totals.peak_prefill_engine;
  const at = (p) => (p ? new Date(p.time * 1000).toLocaleString([], new Date(p.time * 1000).toDateString() === new Date().toDateString()
    ? {hour: "2-digit", minute: "2-digit"} : {weekday: "short", hour: "2-digit", minute: "2-digit"}) : "");
  const dTitle = (peak ? `The fastest single answer's decode since Saguaro started: ${fmt(peak.tok_s, 1)} tok/s at ${at(peak)}, ${fmt(peak.tokens)} tokens into the answer - one answer's own speed over a window of 5 s or more, from 32 tokens on.`
    : "The fastest single answer's decode since Saguaro started: one answer's own speed, from 32 tokens on.")
    + (epeak && epeak.tok_s > 0 ? ` All chats decoding at once peaked at ${fmt(epeak.tok_s, 1)} tok/s (a sum, not one answer's speed).` : "");
  const pTitle = "Prompt tokens read per second (the prefill), counting only the tokens read - not the ones reused from the conversation cache. "
    + (ppeak ? `The fastest single prompt read since Saguaro started: ${fmt(ppeak.tok_s, 1)} tok/s at ${at(ppeak)}, a read of ${fmt(ppeak.tokens)} tokens actually READ - never a reused / restored one - measured over 5 s or more, from 512 tokens on.`
             : "The fastest single prompt read since Saguaro started: the tokens actually read, from 512 tokens on.")
    + (eppeak && eppeak.tok_s > 0 ? ` All reads at once peaked at ${fmt(eppeak.tok_s, 1)} tok/s (a sum, not one read's speed).` : "");
  const writing = gen || many;
  const dSub = writing ? `${fmt(live.writing != null ? live.writing : live.active || 0)} chats` : `last ${speed == null ? "–" : fmt(speed, 1)}`;
  const pSub = readingN ? `${fmt(readingN)} chat${readingN === 1 ? "" : "s"}` : `last ${last && last.prefill_tok_s != null ? fmt(last.prefill_tok_s) : "–"}`;
  const dn = spec.state === "none" || !spec.name || spec.name === "off" ? "" : drafterName(spec.name);
  const specVal = spec.state === "kept" ? fmt(spec.pct, 0) : spec.state === "off" ? "off" : "–";
  const specTip = spec.state === "off" ? "No drafter is running for this answer: every token comes from a full model step"
    : `Drafting: a small drafter proposes tokens and the full model checks them. Shown: the drafts the model kept of those offered, live while an answer is written, else the last answer's. A dash: nothing drafted yet.${spec.state === "kept" && spec.detail ? ` This answer: ${spec.detail}.` : ""}`;
  return html`<section class="card card--wide" aria-label="Throughput">
    <div class="speeds">
      <div class="speed" title=${dTitle}><span class="lbl"><i class="key key--line"></i>Decode · tok/s</span>
        <span class="hval hval--big"><span class="slot">${speed == null ? "–" : fmt(speed, 1)}</span></span>
        <span class="hsub">${dSub} · peak <b>${peak ? fmt(peak.tok_s, 1) : "–"}</b> · all chats <b>${epeak && epeak.tok_s > 0 ? fmt(epeak.tok_s, 1) : "–"}</b></span></div>
      <div class="speed" title=${pTitle}><span class="lbl"><i class="key key--dash"></i>Prefill · tok/s</span>
        <span class="hval hval--mid"><span class="slot">${prefill == null ? "–" : fmt(prefill)}</span></span>
        <span class="hsub">${pSub} · peak <b>${ppeak ? fmt(ppeak.tok_s) : "–"}</b></span></div>
    </div>
    <div class=${`chart-wrap${a || b ? "" : " is-empty"}`}>
      <div class="chart"><svg class="spark spark--hero" viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
        ${a ? html`<path class="spark__area" d=${a.area}/><path class="spark__line" d=${a.line} vector-effect="non-scaling-stroke"/>` : null}
        ${b ? html`<path class="spark__line spark__line--dash" d=${b.line} vector-effect="non-scaling-stroke"/>` : null}</svg>
        <span class="chart__empty">No activity in the last minute</span></div>
      <div class="chart__ax"><span>60 s ago</span><span>now</span></div>
    </div>
    <div class="kpis">
      <div class="kpi" title="Milliseconds per decoded token, from the engine's STAT line while an answer is written"><span class="lbl">Time / token</span>
        <span class="kval"><span class="slot">${ms == null ? "–" : fmt(ms, 1)}</span><span class="u">ms</span></span></div>
      <div class="kpi" title="Share of the routed experts already in VRAM while the answer is written, live from the engine's STAT line, else the last answer's"><span class="lbl">VRAM hit</span>
        <span class="kval"><span class="slot">${hit == null ? "–" : fmt(hit, 1)}</span><span class="u">%</span></span></div>
      <div class="kpi" title=${specTip}><span class="lbl">Drafts kept${dn ? ` · ${dn}` : ""}</span>
        <span class="kval"><span class="slot">${specVal}</span>${spec.state === "kept" ? html`<span class="u">%</span>` : null}</span></div>
      <div class="kpi" title="Requests this server has answered since it started"><span class="lbl">Requests</span>
        <span class="kval"><span class="slot">${m.totals && m.totals.requests != null ? fmt(m.totals.requests) : "–"}</span></span></div>
    </div>
  </section>`;
}

// The Speculation note's drafter: the model drafter alone ("DSpark + Lookup" -> "DSpark"), the lookup only when it drafts alone
function drafterName(name) {
  const parts = String(name || "").split(" + ").filter((p) => p && p !== "Lookup");
  return parts.length ? parts.join(" + ") : name || "";
}

const CHAT_STATES = {queued: ["muted", "Queued"], reading: ["info", "Reading"], thinking: ["accent", "Thinking"],
                     writing: ["accent", "Writing"], tool: ["warn", "Tool call"]};

// the Now rows from /metrics' live.chats, pure (a page-logic test can run it): oldest start first (a stable
// order - it shifts only when a chat starts or ends, never on a tick), one row for every chat queued or with
// the engine whether there are 0, 1 or N of them, and the state counts the counter strip shows (the card
// renders live's own, whose Queued also counts the requests stepped aside for a priority above them)
export function chatsModel(m) {
  const chats = ((m && m.live) || {}).chats || [];
  const rows = [...chats].sort((a, b) => (b.elapsed_s || 0) - (a.elapsed_s || 0));
  const n = {writing: 0, reading: 0, queued: 0};
  for (const c of rows) n[c.state === "queued" ? "queued" : c.state === "reading" ? "reading" : "writing"]++;
  return {rows, n};
}

// The Now card (PLAN-m2-monitor-now): ONE layout for 0, 1 or N chats. A three-cell counter strip - Writing /
// Reading / Queued, a zero muted, Queued counting the requests stepped aside for a priority too (live.queued
// counts those) - and below it a list of fixed-height rows that SCROLL INSIDE the card: .nlist flexes to the box
// the Throughput card sets (.mon__top stretches both to one height, contain:size keeps the list off the card's
// size), so the top row of the page never changes height, more chats scroll instead of growing it, and the
// "+N more" fold and the kv list are gone. A row, in fixed grid tracks: state badge (84px, a stepped-aside one
// reads "Paused"), #conv plus its first words (ellipsised) and tok/s; then the progress meter, generated / max
// compact and the elapsed clock. A value that does not apply is a "–" in its own slot - nothing is inserted or
// removed as the state changes. The U5 read heartbeat lives here: a mostly-cached read shows "staging · done /
// new" in the meta slot, and its per-request figures (the Throughput card once shows the engine's total alone).
function Now({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], cap = (m.context || {}).capacity || {};
  const model = chatsModel(m);
  const convs = Object.fromEntries((live.conversations || []).map((c) => [c.id, c]));
  const cnt = {writing: live.writing != null ? live.writing : model.n.writing,
               reading: live.reading_n != null ? live.reading_n : model.n.reading,
               queued: live.queued != null ? live.queued : model.n.queued};
  const row = (c) => {
    // the conversation id when the server gives one: a resumed turn keeps its chat's label across turns
    const who = c.conv != null ? `#${c.conv}` : (API_NAMES[c.label] || c.label || `chat ${c.id != null ? c.id : ""}`).trim();
    const conv = convs[c.conv];
    const words = conv && conv.words ? conv.words.replace(/^"/, "") : "";
    const [tone, text, btitle] = pausedBadge(c) || CHAT_STATES[c.state] || ["muted", c.state];
    const reading = c.state === "reading";
    let pct = null, rate = null, meta, metaDim = "";
    if (reading) {
      if (c.prompt_total) pct = Math.min(100, (100 * (c.prompt_read || 0)) / c.prompt_total);
      rate = c.prefill_tok_s ? fmt(c.prefill_tok_s) : null;
      if (c.read_new != null) {   // U5 read heartbeat: the stage and done/new of the new tokens, every second
        meta = `${c.read_stage === "stage" ? "staging · " : ""}${compact(c.read_done || 0)}`;
        metaDim = ` / ${compact(c.read_new)}`;
      } else if (c.prompt_total) { meta = compact(c.prompt_read || 0); metaDim = ` / ${compact(c.prompt_total)}`; }
      else meta = compact(c.prompt_tokens);
    } else if (c.state === "queued") {
      meta = c.prompt_tokens ? compact(c.prompt_tokens) : "–";
      if (c.prompt_tokens) metaDim = " in line";
    } else {
      pct = c.max_tokens ? Math.min(100, (100 * (c.generated || 0)) / c.max_tokens) : null;
      rate = c.tok_s ? fmt(c.tok_s, 1) : null;
      meta = compact(c.generated || 0);
      if (c.max_tokens) metaDim = ` / ${compact(c.max_tokens)}`;
    }
    if (c.paused_for_priority) rate = null;    // (a stepped-aside answer decodes nothing: the slot holds "–")
    // the tags a fixed row has no column for (until the priority/flags columns come): what they said, in the tooltip
    const tip = [`${who}${words ? ` ${words}` : ""}`,
                 c.priority && c.priority !== "normal" ? `${c.priority} priority` : null,
                 turboBadge(c.turbo) ? `Turbo ${turboBadge(c.turbo)}` : null].filter(Boolean).join(" · ");
    return html`<div class="nrow">
      <${StateBadge} tone=${tone} text=${text} title=${btitle}/>
      <span class="nrow__who" title=${tip}>${c.conv != null ? html`<b>#${c.conv}</b> ` : ""}${words || API_NAMES[c.label] || c.label || ""}</span>
      <span class="slot w5">${rate != null ? rate : "–"}</span>
      <span class="nrow__bar"><span class=${`nmeter${reading ? " nmeter--info" : ""}`} role="progressbar"
        aria-valuenow=${pct == null ? null : Math.round(pct)} aria-valuemin="0" aria-valuemax="100"
        aria-label=${`${who}${words ? ` ${words}` : ""}: ${text}`}><i style=${`width:${pct || 0}%`}></i></span></span>
      <span class="nrow__meta"><span class="slot w6">${meta}</span>${metaDim ? html`<span class="muted">${metaDim}</span>` : null}</span>
      <span class="slot w5 muted">${clock(c.elapsed_s)}</span></div>`;
  };
  return html`<section class="card nowc" aria-label="Now">
    <div class="card__head"><span class="card__title">Now</span><span class="card__sub">${cap.slots ? `${fmt(cap.slots)} slots` : ""}</span></div>
    <div class="counters">${[["Writing", cnt.writing], ["Reading", cnt.reading], ["Queued", cnt.queued]].map(
      ([k, v]) => html`<div class=${`counter${v ? "" : " is-zero"}`}><span class="lbl">${k}</span><b>${fmt(v)}</b></div>`)}</div>
    <div class="nlist">${S.reload ? html`<div class="nempty"><span>Reloading the model</span>
        <span>a ${ctxfmt(S.reload.to)} context - requests wait until it is back</span></div>`
      : model.rows.length ? model.rows.map(row)
      : html`<div class="nempty"><span>Nothing running</span>${last ? html`<span>last answer <b>${fmt(last.output_tokens)}</b>
          tokens · <b>${fmt(last.decode_tok_s, 1)}</b> tok/s · <b>${clock(last.duration_s)}</b></span>`
          : html`<span>no request yet</span>`}</div>`}</div>
  </section>`;
}

// what QFN reports beside the bar (PLAN-t6b-stats-ui): the RAM its HMEM line pinned for the K/V host copies, the
// context memory its KMEM line budgets on the cards, and each place's last turn save on disk (the engine's
// sess_event=turn_saved) - from the /metrics fields the driver passes through (m.engine.context_ram,
// m.engine.slot_memory, m.context.turn_saves).  Pure: a page-logic test can run it.
export function contextFacts(eng = {}, C = {}) {
  const out = [];
  const cr = eng.context_ram;
  if (cr && +cr.pinned > 0) {
    const whole = +cr.whole > +cr.pinned ? ` (${gb(+cr.whole)} GB if every slot were full)` : "";
    out.push(`${gb(+cr.pinned)} GB of RAM pinned for the context's K/V${whole}`);
  }
  const sm = eng.slot_memory;
  if (Array.isArray(sm) && sm.length) {
    const lim = sm.reduce((a, c) => a + (+c.total || 0) + (+c.givable || 0), 0);
    const used = sm.reduce((a, c) => a + Math.max(0, (+c.total || 0) - (+c.free || 0)), 0);
    if (lim > 0) out.push(`context memory: ${gb(used)} of ${gb(lim)} GB budgeted on its cards`);
  }
  const ts = C.turn_saves;
  if (ts && Object.keys(ts).length) {
    const sz = (b) => (b >= GIB ? `${gb(b, 1)} GB` : `${fmt(b / (2 ** 20))} MB`);
    out.push("last turn save on disk: " + Object.entries(ts)
      .map(([p, s]) => `${p} ${kfmt(s.tokens)} tokens, ${sz(+s.bytes || 0)}${s.at ? ` ${ago(Date.now() / 1000 - s.at)} ago` : ""}`)
      .join(" · "));
  }
  return out;
}

// ------------------------------------------------------------------ the context: the ENGINE's context, aggregate in use over what it can hold
// every chat in a slot (active or idle-in-slot) of its positions, split into VRAM (inside each chat's VRAM window),
// RAM (positions streamed to pinned RAM), PARKED (conversations the engine parked in RAM outside a slot) and FREE to
// the capacity - the BINDING limit, labelled with which one it is: "limit: 8 x 1M positions" or "limit: memory (RAM)"
// (PLAN-context-panel; the server's m.context, from the conversations' rows and the engine's re-reported VRAM lines).
// A conversation saved on disk is not counted. Without m.context (an engine printing no VRAM lines) the card keeps
// following the newest request the way it did before; the per-chat rows below stay as they are either way.
function ContextCard({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], eng = m.engine || {};
  const max = eng.max_context || 0;
  if (!max) return null;
  const running = live.state === "reading" || live.state === "generating";
  let prompt = 0, reused = null, written = 0, what = "";
  if (running) {
    prompt = live.prompt_tokens || 0; reused = live.prompt_reused; written = live.generated || 0;
    what = live.active > 1 ? `the newest of ${fmt(live.active)} answers being written` : "the request being answered";
  } else if (last) {
    prompt = last.prompt_tokens || 0; reused = last.reused; written = last.output_tokens || 0; what = "the last request";
  }
  const r = reused == null ? null : Math.min(reused, prompt);
  const segs = [...(r == null ? [] : [{k: "reused", label: "Reused from the cache", n: r}]),
                {k: "fresh", label: r == null ? "Prompt" : "Read new", n: prompt - (r || 0)}, {k: "written", label: "Written", n: written}];
  const used = Math.min(max, prompt + written), free = Math.max(0, max - used), pct = (100 * used) / max;
  const win = +eng.kv_resident || 0, showWin = win > 0 && win < max;
  // (the VRAM window is KV streaming's --kv-resident: Models > Engine settings > Prompts and cache, GLM and MiniMax alike -
  // under a supervisor that menu is gone and the window lives in the model's config file)
  const sup = S.health && S.health.supervisor;
  // what a chat's cache costs, live from its size: the engine's own bytes per token (QFN Q8: 12672 = 12 QSA
  // layers x 1056 B); without that report no size is claimed (the load-time kv_ram_bytes is a snapshot, not live)
  const kbt = +eng.kv_bytes_token || 0;
  const GBb = (b) => `${fmt(b / GIB, b >= 10 * GIB ? 1 : 2)} GB`;
  const actChats = ((live.chats || []).filter((c) => c.state !== "queued"));
  const manyChats = running && actChats.length > 1;
  let cacheTot = null;
  if (kbt && manyChats) {
    const v = actChats.reduce((a, c) => a + (c.cache_vram_bytes || 0), 0);
    const rm = actChats.reduce((a, c) => a + (c.cache_ram_bytes || 0), 0);
    cacheTot = {n: actChats.length, all: GBb(v + rm), vram: GBb(v), ram: GBb(rm)};
  }
  const chatBar = (c) => {
    const who = API_NAMES[c.label] || c.label || `chat ${c.conv != null ? c.conv : c.id != null ? c.id : ""}`;
    const cv = c.cache_vram_bytes || 0, cr = c.cache_ram_bytes || 0, ctot = cv + cr;
    return html`<div class="ctx__chat" title=${`${who}: ${fmt(c.context_used)} of ${fmt(max)} positions`}>
      <span class="ctx__chat__who">${who}</span>
      <span class="ctx__chat__bar" role="img" aria-label=${`${fmt(c.context_used)} tokens${kbt && ctot ? `, ${GBb(ctot)} of K/V: ${GBb(cv)} in VRAM, ${GBb(cr)} in RAM` : ""}`}>
        <i class="ctx__chat__vram" style=${`flex-grow:${Math.max(ctot ? cv : (c.context_used || 0), 1)}`}></i>
        ${ctot && cr ? html`<i class="ctx__chat__ram" style=${`flex-grow:${cr}`}></i>` : null}</span>
      <span class="ctx__chat__nums num">${fmt(c.context_used)}${kbt && ctot ? ` · ${GBb(ctot)}` : ""}</span></div>`;
  };
  const C = m.context;
  if (C && C.capacity) {   // ---------------- the engine's own bar: what every chat in a slot holds, of what it can hold
    const cap = C.capacity, cu = C.used || {}, pk = C.parked || {}, free = C.free || 0;
    const segs = [{k: "vram", label: "In VRAM", n: cu.vram_tokens || 0, b: cu.vram_bytes}];
    if ((cu.ram_tokens || 0) > 0) segs.push({k: "ram", label: "Streamed in RAM", n: cu.ram_tokens, b: cu.ram_bytes});
    if ((pk.bytes || 0) > 0) segs.push({k: "parked", label: "Parked in RAM", n: pk.tokens, b: pk.bytes});
    // flex sizes the bar: positions where they are known, else a stand-in so the segment shows at all
    const grow = (s) => (s.n != null && s.n > 0 ? s.n : (pk.bytes && s.n == null ? Math.max(1, Math.round((cu.tokens || 0) / 40)) : 0));
    const nAt = (s) => s.n != null ? `${fmt(s.n)} tokens` : "";
    const capTok = cap.tokens || 1, pctv = (100 * (cu.tokens || 0)) / capTok;
    const limit = cap.kind === "memory" ? `limit: memory (${cap.which})`
                : `limit: ${fmt(cap.slots)} x ${ctxfmt(cap.max_context)} positions`;
    const aria = `${fmt(cu.tokens || 0)} of ${fmt(cap.tokens)} tokens in use on the engine`
      + segs.map((s) => `, ${s.label.toLowerCase()} ${nAt(s)}${s.b ? `${s.n != null ? " " : ""}(${GBb(s.b)})` : ""}`).join("")
      + (free ? `, free ${fmt(free)}` : "");
    const facts = contextFacts(eng, C);   // (QFN's context RAM / slot memory / turn saves: lines beside the bar)
    const enote = (cu.tokens || 0) === 0 && !(pk.bytes > 0)
      ? "No conversation in a slot yet: the context fills as chats go on - every chat in a slot counts here, one that "
        + "the engine parked in RAM apart from them, and one saved on disk not at all."
      : `Every chat in a slot at once: ${segs.map((s) => `${s.label.toLowerCase()} ${nAt(s)}${s.b ? ` (${GBb(s.b)})` : ""}`).join(", ")}.`
        + (pk.bytes > 0 ? " Conversations the engine parked in RAM sit outside its slots; a conversation saved on disk is not counted." : "");
    return html`<section class="card" aria-label="Context">
      <div class="card__head"><span class="card__title">Context</span><span class="card__sub">${limit}</span></div>
      <div class="ctx__nums"><span class="ctx__big num">${fmt(cu.tokens || 0)}<small>/ ${fmt(cap.tokens)} tokens</small></span>
        <span class="ctx__pct num"><b>${pctv > 0 && pctv < 0.1 ? "< 0.1" : fmt(pctv, pctv > 0 && pctv < 10 ? 1 : 0)}%</b> used · ${fmt(free)} left</span></div>
      <div class="ctx__track"><div class="ctxbar" role="img" aria-label=${aria}>
        ${segs.map((s) => html`<span class=${`ctxbar__${s.k}`} style=${`flex-grow:${grow(s)}`}></span>`)}
        ${free > 0 ? html`<span style=${`flex-grow:${free}`}></span>` : null}</div></div>
      <div class="legend">${segs.map((s) => html`<span><i class=${`sw sw--${s.k}`}></i>${s.label}
        <b class="num">${[nAt(s), s.b ? GBb(s.b) : "", s.k === "parked" && pk.conversations
          ? `${fmt(pk.conversations)} conversation${pk.conversations === 1 ? "" : "s"}` : ""].filter(Boolean).join(" · ")}</b></span>`)}
        <span><i class="sw sw--free"></i>Free <b class="num">${fmt(free)}</b></span></div>
      ${facts.length ? html`<p class="card__note">${facts.join(" · ")}</p>` : null}
      ${cacheTot || manyChats ? html`<div class="ctx__chats">
        ${cacheTot ? html`<p class="ctx__chats__tot num">${fmt(cacheTot.n)} chats: ${cacheTot.all} of K/V, ${cacheTot.vram} in VRAM, ${cacheTot.ram} in RAM</p>` : null}
        ${actChats.map(chatBar)}
        <p class="ctx__chats__lgd"><span><i class="ctx__chat__vram"></i>VRAM window</span><span><i class="ctx__chat__ram"></i>in RAM</span></p></div>` : null}
      <p class="card__note card__note--tip">${enote}</p>
    </section>`;
  }
  const W = ctxfmt(win), where = showWin
    ? (sup ? `The window is a setting in this model's config file: ${sup} starts the engine with it.`
           : "The window is a setting: Models › Engine settings › Prompts and cache › Positions each layer keeps in VRAM.")
    : "The size is a setting: Settings › Model › Context size.";
  const pastNote = used > win ? (kbt ? `This chat is past the ${W} VRAM window: about ${GBb(used * kbt)} of K/V, `
                                       + `${GBb(win * kbt)} in GPU memory and ${GBb((used - win) * kbt)} kept in RAM.`
                            : `This chat is past the ${W} VRAM window: its cache is kept in RAM, ${W} tokens of it in GPU memory and the rest copied in when needed.`)
    : `VRAM window: a chat up to ${W} tokens keeps its whole cache in GPU memory. A longer one keeps it in RAM, ${W} tokens of it in GPU memory and the rest copied in when needed.`;
  const note = !running && !last ? "No conversation yet: the context fills as a chat goes on, with every message, file and tool result in it."
    : showWin ? pastNote
    : "What the model holds at once: the chat, its files and tool results. A chat longer than this is refused: start a new one, or give the model a bigger context.";
  const aria = `${fmt(used)} of ${fmt(max)} tokens in use` + segs.map((s) => `, ${s.label.toLowerCase()} ${fmt(s.n)}`).join("");
  return html`<section class="card" aria-label="Context">
    <div class="card__head"><span class="card__title">Context</span><span class="card__sub">${what || ""}</span></div>
    <div class="ctx__nums"><span class="ctx__big num">${fmt(used)}<small>/ ${fmt(max)} tokens</small></span>
      <span class="ctx__pct num"><b>${pct > 0 && pct < 0.1 ? "< 0.1" : fmt(pct, pct > 0 && pct < 10 ? 1 : 0)}%</b> used · ${fmt(free)} left</span></div>
    <div class=${`ctx__track${showWin ? " ctx__track--win" : ""}`}>
      ${showWin ? html`<span class="ctx__win" style=${`left:${(100 * win) / max}%`}><span>VRAM window · ${ctxfmt(win)}</span></span>` : null}
      <div class="ctxbar" role="img" aria-label=${aria}>${segs.filter((s) => s.n > 0).map((s) => html`<span class=${`ctxbar__${s.k}`} style=${`flex-grow:${s.n}`}></span>`)}
        <span style=${`flex-grow:${free}`}></span></div></div>
    <div class="legend">${segs.map((s) => html`<span><i class=${`sw sw--${s.k}`}></i>${s.label} <b class="num">${fmt(s.n)}</b></span>`)}
      <span><i class="sw sw--free"></i>Free <b class="num">${fmt(free)}</b></span></div>
    ${cacheTot || manyChats ? html`<div class="ctx__chats">
      ${cacheTot ? html`<p class="ctx__chats__tot num">${fmt(cacheTot.n)} chats: ${cacheTot.all} of K/V, ${cacheTot.vram} in VRAM, ${cacheTot.ram} in RAM</p>` : null}
      ${actChats.map(chatBar)}
      <p class="ctx__chats__lgd"><span><i class="ctx__chat__vram"></i>VRAM window</span><span><i class="ctx__chat__ram"></i>in RAM</span></p></div>` : null}
    <p class="card__note card__note--tip">${note} ${where}</p>
  </section>`;
}

// ------------------------------------------------------------------ where the experts live (the engine's STAT lines)
// GLM's engine: where each routed expert came from while the model writes; DeepSeek's (maya-ds4): the experts the CPU lane
// computed, what the storage read, the cache's moves and the n-gram memory (Engram) a token; MiniMax's (maya-mm3): the
// experts its CPU lane computed from the pinned pool
const TIER_SETS = {
  glm: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts pulled over PCIe from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
  ],
  ds4: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
    {key: "engram_ms", label: "N-gram memory", unit: " ms/tok", digits: 2, sub: "n-gram lookups"},
  ],
  mm3: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from pinned RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts copied into the VRAM cache"},
  ],
  // Hy4-Flash (saguaro-hy4): the experts its CPU lane computed from RAM and its n-gram table's read time a token
  hy4: [
    {key: "cpu", label: "On the CPU", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "engram_ms", label: "N-gram memory", unit: " ms/tok", digits: 2, sub: "the n-gram table's read time"},
  ],
  // Inkling 2 (saguaro-ik2): every expert in VRAM (the resident path), or a tier of them with the rest in pinned RAM -
  // fetched over PCIe by the GPU or computed by the CPU lane (the offload path)
  ik2: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts the GPU fetched from pinned RAM"},
    {key: "cpu", label: "On the CPU", unit: "/tok", digits: 2, sub: "experts the CPU lane computed from RAM"},
  ],
  // Qwen3.8-Flash-Next (saguaro-qfn, INFO engine_kind=qfn): the CPU computes the experts VRAM does not hold, from
  // RAM or read from the model file; the drafts' windows count too
  qfn: [
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "completed expert moves into VRAM per generated token"},
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 1, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the model file"},
  ],
};
export const tierSet = (eng) => TIER_SETS[["ds4", "mm3", "qfn", "hy4", "ik2"].includes(eng && eng.engine_kind) ? eng.engine_kind : "glm"];
// Inkling 2 before its first STAT (the engine's INFO path=: resident / offload / cache): where its experts are
export function ik2Experts(eng) {
  const n = +eng.gpus || 1;
  if (eng.path === "resident") return n > 1 ? `Every expert is in VRAM, split across ${n} GPUs.` : "Every expert is in VRAM on its one GPU.";
  if (eng.path === "offload") return "The experts tokens pick most are in VRAM; the GPU fetches the others from pinned RAM as they are routed, or the CPU computes them there.";
  if (n === 1 && +eng.experts > 0 && +eng.expert_slots >= +eng.experts) return "Every expert is in VRAM on its one GPU.";
  return n > 1 ? `Every expert is in VRAM, split across ${n} GPUs.`
    : "On one 16 GB card part of the experts are streamed from RAM as they are routed; a second card (or a 24 GB one) holds them all.";
}
function Tiers({t, eng}) {
  if (eng && eng.engine_kind === "ik2" && !(t && t.now)) {
    return html`<section class="card" aria-label="Where the experts live">
      <div class="card__head"><span class="card__title">Where the experts live</span>
        <span class="card__sub">${eng.kv ? `KV cache ${String(eng.kv).toUpperCase()}` : ""}</span></div>
      <p class="card__note">${ik2Experts(eng)} Expert counts appear once the model writes.</p>
    </section>`;
  }
  const hy4 = !!(eng && eng.engine_kind === "hy4");
  // (Hy4-Flash: where its experts live is its start's placement (INFO experts / vram_slots) - shown from the start, before
  //  an answer's readings; the others' from their STAT lines)
  if (!(t && t.now) && !(hy4 && +eng.experts > 0)) return null;
  // (STAT lines with no expert tiers - an engine's drafting figures alone: nothing to show here)
  if (eng && eng.engine_kind === "ik2" && t.now.vram_used == null && t.now.ram_used == null) return null;
  const ds4 = !!(eng && eng.engine_kind === "ds4"), mm3 = !!(eng && eng.engine_kind === "mm3");
  const qfn = !!(eng && eng.engine_kind === "qfn");
  const set = tierSet(eng);
  const n = (t && t.now) || {}, h = (t && t.history) || {};
  const helper = ds4 && ((n.helper_held || 0) > 0 || (n.helper || 0) > 0 || +eng.helper_allocated_bytes > 0);
  const helperHeld = n.helper_held != null ? n.helper_held : +eng.helper_slots || 0;
  const age = n.time ? Math.max(0, Date.now() / 1000 - n.time) : null;
  const stale = age != null && age > 30;               // a reading from the last answer, not live
  // VRAM, RAM and the rest on the SSD - DeepSeek's (maya-ds4) the same keys: its RAM the copies or the read-ahead
  const {vu, ru, total, disk, vramGb, ramGb, diskGb} = tierShares(n, eng || {});
  let tip = "";
  if (ds4) {
    if (!stale && n.disk_mb != null && n.disk_mb >= 500) tip = "Much of every token is read from the SSD: more RAM keeps more of the model's experts cached, and answers get faster.";
    else if (!stale && n.vram_hit != null && n.vram_hit < 0.5)
      tip = helper && !n.helper_dead ? "Most selections miss the primary cache; the helper handles some before CPU fallback."
                   : "Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.";
  } else if (!stale && n.disk != null && n.disk >= 3) {
    tip = "Many experts are read from the SSD for every token: more RAM, a smaller model or a shorter context makes answers faster.";
  } else if (mm3 || qfn || hy4) {   // (MiniMax, QFN, Hy4-Flash: the CPU computes the experts VRAM
    //  does not hold)
    if (!stale && n.vram_hit != null && n.vram_hit < 0.5) tip = "Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.";
  } else if (!stale && n.vram_hit != null && n.vram_hit < 0.85 && (n.ram_fetch || 0) >= 4) {
    tip = "Most misses come from RAM over PCIe: more VRAM (or a second GPU) keeps more experts on the card.";
  }
  const pc = (x) => (100 * x) / total;
  return html`<section class=${`card${stale ? " is-stale" : ""}`} aria-label="Where the experts live">
    <div class="card__head"><span class="card__title">${helper ? "Primary cache and RAM backing" : "Where the experts live"}</span>
      <span class="card__sub">${age == null ? (hy4 ? `${fmt(total)} routed experts · no answer yet` : "")
        : stale ? `last reading ${ago(age)} ago, from the last answer` : `live · ${fmt(total)} routed experts`}</span></div>
    <div class="tierbar" role="img" aria-label=${hy4 ? `${fmt(pc(vu), 0)}% of the experts in VRAM, ${fmt(pc(ru), 0)}% in RAM, computed on the CPU`
      : `${fmt(pc(vu), 0)}% of the experts in VRAM, ${fmt(pc(ru), 0)}% in ${ds4 ? "RAM" : "pinned RAM"}, ${fmt(pc(disk), 0)}% on the SSD only`}>
      <span class="tierbar__vram" style=${`flex-grow:${vu}`}></span><span class="tierbar__ram" style=${`flex-grow:${ru}`}></span>
      <span class="tierbar__disk" style=${`flex-grow:${disk}`}></span></div>
    ${hy4 ? html`<div class="legend">
      <span><i class="sw sw--vram"></i>VRAM <b class="num">${fmt(vu)} · ${fmt(pc(vu), 0)}%</b></span>
      <span><i class="sw sw--ram"></i>RAM, computed on the CPU <b class="num">${fmt(ru)} · ${fmt(pc(ru), 0)}%</b></span></div>` : html`<div class="legend">
      <span><i class="sw sw--vram"></i>${helper ? "Primary VRAM" : "VRAM"} <b class="num">${fmt(vu)} · ${fmt(vramGb, 1)} GB</b></span>
      <span><i class="sw sw--ram"></i>${ds4 ? "RAM" : "Pinned RAM"} <b class="num">${fmt(ru)} · ${fmt(ramGb, 1)} GB</b></span>
      <span><i class="sw sw--disk"></i>SSD only <b class="num">${fmt(disk)}${diskGb == null ? "" : ` · ${fmt(diskGb, 1)} GB`}</b></span></div>`}
    <div class=${`tiles${set.length === 4 ? " tiles--4" : ""}`}>
      ${set.map((x) => {
        const v = n[x.key];
        let sub = x.sub, tip = null;
        if (x.key === "engram_ms" && eng && eng.engram_lookups) sub = `${fmt(+eng.engram_lookups)} n-gram lookups a token`;
        if (x.key === "engram_ms" && n.eg_lookup_rows > 0) {   // (its host cache, #522: the share found in RAM)
          sub += ` · ${fmt((100 * (n.eg_lookup_hits || 0)) / n.eg_lookup_rows, 0)}% from its RAM cache`;
          tip = `N-gram memory's RAM cache: ${fmt(n.eg_cache_rows || 0)} of ${fmt(n.eg_cache_cap || 0)} rows held; ` +
                `${fmt(n.eg_lookup_rows)} lookups since the start, ${fmt(n.eg_lookup_hits || 0)} found in RAM, ` +
                `${fmt(n.eg_lookup_reads || 0)} read from the SSD`;
        }
        if ((x.key === "disk" || x.key === "ram_fetch") && v == null && ds4) sub = "not measured on this system";
        return html`<div class="tile" title=${tip}><span class="stat__label">${x.label}</span>
          <${Num} v=${v == null ? null : fmt(v, x.digits)} unit=${x.unit}/>
          <span class="tile__sub">${stale ? "last answer: " : ""}${sub}</span>
          <${Spark} values=${(h[x.key] || []).map((y) => (y == null ? 0 : y))} tone=${x.tone || ""}/></div>`;
      })}
    </div>
    ${helper ? html`<p class="card__note">${n.helper_dead ? "Helper unavailable; its selections fall back to the CPU."
      : `Helper GPU: ${fmt(helperHeld)} profiled cached experts${n.helper == null ? "" : ` · ${fmt(n.helper, 2)} selections / evaluated token`}.`}
      The bar shows primary VRAM and RAM backing. The helper pool is separate; CPU backing remains available for fallback.</p>` : null}
    ${tip ? html`<p class="card__note">${tip}</p>` : null}
  </section>`;
}

// ------------------------------------------------------------------ what fills the GPUs (/metrics gpu_map)
// One table-like grid (PROPOSAL change 5): a single header row of uppercase labels, and rows carrying nothing but
// numbers - GPU id over its layers | the memory bar | used GB | load | power | temperature | PCIe in - with fixed
// tracks (css .gtab), so no live value moves a column. A totals row ("All") carries what the System cards' GPU tiles
// used to. The card model is said once in the sub ("4 × Tesla T4 · PCIe Gen3 x16"), because all cards usually are the
// same: a row shows its own name only when the cards differ. The split's age and the pool-lending note live in
// tooltips (the note on the hatched segment), the restart advice in a Banner; opening a row still shows gpuDetail,
// where the descriptive sentences belong. A reading the card does not have - Apple's unified memory without PCIe,
// power or temperature; AMD or Pascal cards read from other sources, and any of them missing one (ADDENDUM 8) - is a
// "–" in the same fixed slot: the row keeps its geometry.  No VRAM lines: NVML's memory, from five GPUs
const GPU_PARTS = [
  {key: "weights", label: "Model weights"}, {key: "kv", label: "KV cache"}, {key: "act", label: "Activations"},
  {key: "prompt", label: "Prompt buffers"}, {key: "tp", label: "Tensor parallel"},
  {key: "drafter", label: "Drafter"}, {key: "pool", label: "Expert pool"}, {key: "helper", label: "Helper experts"},
  {key: "vision", label: "Vision encoder"},
  {key: "rest", label: "CUDA and the rest"}, {key: "other", label: "Other programs"},
];
const GPU_PLAIN_FROM = 5;
const gpuKey = (g) => String(g.index != null ? g.index : `d${g.dev}`);
const gpuLabel = (g) => `GPU ${g.index ?? g.dev}`;
const gpuName = (g) => (g.name || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "").replace(/^AMD /, "").replace(/^Radeon /, "");
// how fresh the engine's split of this card is (PLAN-vram-live): an engine re-prints its VRAM lines when a card's
// split moves, so the age says a stale split - "as measured at the start" only ever stays on a card that cannot move
const gpuAge = (g) => (g.split_age == null ? "" : g.split_age < 90 ? `split as of ${Math.max(1, Math.round(g.split_age))} s ago`
  : `split as of ${Math.round(g.split_age / 60)} min ago`);
const gpuGb = (b) => `${gb(b, b < GIB ? 2 : 1)} GB`;
const gpuList = (gs) => gs.length === 1 ? gpuLabel(gs[0])
  : `GPUs ${gs.slice(0, -1).map((g) => g.index ?? g.dev).join(", ")} and ${gs[gs.length - 1].index ?? gs[gs.length - 1].dev}`;
// the layers a GPU holds, in the row's narrow slot the way the table shows it ("L 0–10", "L 3")
const dsparkEngine = (eng) => eng.engine_kind === "ds4" || eng.engine_kind === "mm3";
function gpuLayers(g) {
  if (!g.layers) return "";
  const [a, last] = g.layers;                       // (every engine reports first-last inclusive)
  return a < 0 || last < a ? "" : last > a ? `L ${a}–${last}` : `L ${a}`;
}
// the cards as the table's sub and the header's model line name them: one clean model said N times
// ("4 × Tesla T4"), every model once when the cards differ ("Apple M4 + RX 9070 XT"), "" when nothing says one.
// Pure: a page-logic test can run it.
export function gpuModelsLine(m) {
  const map = (m && m.gpu_map) || [];
  let names = map.map((g) => gpuName(g)).filter(Boolean);
  if (!names.length) names = String(((m || {}).hardware_static || {}).gpu_name || "").split(" + ")
    .map((s) => gpuName({name: s})).filter(Boolean);
  if (!names.length) return "";
  const uniq = [...new Set(names)];
  return uniq.length === 1 ? (names.length > 1 ? `${names.length} × ${uniq[0]}` : uniq[0]) : names.join(" + ");
}
// the PCIe link, said once when every card has one ("PCIe Gen3 x16"; every card's own stays in its cell's
// tooltip); cards without a PCIe at all - Apple's unified memory - leave the segment out (ADDENDUM 8)
function gpuLinkLine(m, reads) {
  const rs = (reads && reads.length ? reads : ((m || {}).hardware || {}).gpus) || [];
  const links = rs.map((g) => (g.pcie_gen_max || g.pcie_gen)
    ? `Gen${g.pcie_gen_max || g.pcie_gen}${g.pcie_width ? ` x${g.pcie_width}` : ""}` : null);
  if (!rs.length || links.some((l) => l == null)) return "";
  return `PCIe ${[...new Set(links)].join(" + ")}`;
}
// the memory the expert pool could have at the next start (the advice the GPU card's note used to print):
// another program's hold, or a card's free memory, worth N more experts after a restart. "" when the pool is
// already complete, there is no engine split to grow, or nothing is held back.  Pure: a page-logic test can run it.
export function gpuAdvice(eng = {}, map) {
  if (!map || !map.length) return "";
  if (eng.expert_slots && eng.experts && eng.expert_slots >= eng.experts) return "";
  const one = map.length === 1;
  const more = (g, b) => (g.slots && (g.parts || {}).pool ? Math.max(0, Math.floor(b / (g.parts.pool / g.slots))) : 0);
  const where = (gs) => (one ? "this GPU" : gpuList(gs));
  const pools = (gs) => (one ? "the expert pool" : gs.length > 1 ? "their expert pools" : "its expert pool");
  // A dedicated helper (or drafter-only device) has no primary pool to grow on restart.
  const hasPrimaryPool = (g) => g.slots > 0 && (g.parts || {}).pool > 0;
  const others = map.filter((g) => hasPrimaryPool(g) && (g.parts.other || 0) >= 0.5 * GIB);
  if (others.length) {
    const b = others.reduce((a, g) => a + g.parts.other, 0), n = others.reduce((a, g) => a + more(g, g.parts.other), 0);
    return `Other programs hold ${gb(b)} GB on ${where(others)}: with them closed, a restart gives ${pools(others)} about ${fmt(n)} more experts.`;
  }
  const frees = map.filter((g) => hasPrimaryPool(g) && !g.vision_lent && (g.free || 0) >= 2 * GIB);
  if (frees.length) {
    const b = frees.reduce((a, g) => a + g.free, 0), n = frees.reduce((a, g) => a + more(g, g.free - GIB), 0);
    return `${gb(b)} GB of ${where(frees)} are free: a restart gives ${pools(frees)} about ${fmt(n)} more experts.`;
  }
  return "";
}
// the KV cache streams from RAM only beyond its VRAM window (DeepSeek's engine: a window as long as the context)
const kvWindow = (eng, ctx) => (+eng.kv_resident > 0 && +eng.kv_resident < ctx ? +eng.kv_resident : 0);
function gpuSegs(g, eng) {
  const p = g.parts || {}, draft = eng.dflash ? "DFlash2" : +eng.mtp ? "MTP" : dsparkEngine(eng) ? "DSpark" : "";
  return GPU_PARTS.filter((d) => (p[d.key] || 0) > 0 || d.key === "pool" || d.key === "kv")
    .map((d) => ({key: d.key, bytes: p[d.key] || 0, label: d.key === "drafter" && draft ? `Drafter (${draft})` : d.label}))
    .concat([{key: "free", label: "Free", bytes: g.free || 0}]);
}
// the temperature colour - the only value in the table that carries a status colour (PROPOSAL 2.7)
const heat = (t) => (t >= 87 ? "is-hot" : t >= 80 ? "is-warm" : "");
function gpuDetail(g, segs, m) {
  const eng = m.engine || {}, live = m.live || {}, last = (m.requests || [])[0];
  const ctx = g.ctx || eng.max_context || 0;
  const inUse = live.state !== "idle" ? (live.prompt_tokens || 0) + (live.generated || 0)
              : last ? (last.prompt_tokens || 0) + (last.output_tokens || 0) : 0;
  const sub = {
    weights: "attention, shared experts and the other dense tensors",
    kv: (kvWindow(eng, ctx) ? `${ctxfmt(kvWindow(eng, ctx))} of ${ctxfmt(ctx)} positions here, the rest in RAM` : `${ctxfmt(ctx)} positions`) +
        (inUse ? ` · ${kfmt(inUse)} in use` : "") + (g.kv_ram ? ` · ${gb(g.kv_ram)} GB pinned in RAM` : ""),
    act: "one token's working buffers",
    prompt: "a long prompt's chunks: their working buffers and the ring the CPU lane's experts stream through",
    tp: g.tp_n > 1 ? `the copies a group of ${g.tp_n} GPUs needs: the tensors each of them holds whole, and its layers' KV cache` : "",
    drafter: [g.drafter ? `weights ${gb(g.drafter, 2)} GB` : "", g.window ? `verify window ${gb(g.window, 2)} GB` : ""].filter(Boolean).join(" · "),
    pool: [g.slots ? `${fmt(g.slots)} expert slots` : "", g.borrow ? `prompts borrow up to ${gb(g.borrow)} GB of it` : ""].filter(Boolean).join(" · "),
    helper: "separate helper expert pool; CPU backing available for fallback",
    vision: g.vision_lent ? "the pool's tail, while it encodes" : g.vision_own ? "the vision tower, in the engine's process" : "its own process",
    rest: "the driver's reserve and context, conversation snapshots and small buffers",
    other: "processes that are not Saguaro's",
    free: (g.free || 0) < 1.5 * GIB ? "kept free for the driver and the sampler" : "unused",
    used: "",
  };
  return html`<div class="gpulegend">${segs.map((s) => html`<div class="gpulegend__item" data-k=${s.key}>
    <i class=${`sw${s.key === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${s.key})`}></i><span>${s.label}</span>
    <b class="num">${gpuGb(s.bytes)}</b><span class="gpulegend__sub">${sub[s.key] || ""}</span></div>`)}</div>`;
}
function GpuMap({m}) {
  const [open, setOpen] = useState(store.get("gpu-open", null));   // the row opened (several GPUs), remembered here
  const [focus, setFocus] = useState(null);                        // the legend part a pointer is over (bars dim round it)
  let map = m.gpu_map;
  const hw = m.hardware || {}, reads = hw.gpus || [];
  const plain = !map || !map.length;   // (no VRAM lines: NVML's memory in use, from five GPUs)
  if (plain && reads.length >= GPU_PLAIN_FROM) {
    const names = ((m.hardware_static || {}).gpu_name || "").split(" + ");
    map = reads.map((r, i) => ({index: r.index, name: names.length === reads.length ? names[i] : "", total: r.mem_total || 0,
                                free: Math.max(0, (r.mem_total || 0) - (r.mem_used || 0)), parts: {used: r.mem_used || 0}}));
  }
  if (!map || !map.length) return null;
  const eng = m.engine || {}, live = m.live || {}, one = map.length === 1, fold = !one && !plain;
  const byIndex = Object.fromEntries(reads.map((r) => [String(r.index), r]));
  const differ = new Set(map.map((g) => gpuName(g))).size > 1;     // (the row carries its name only when the cards differ)
  const rows = map.map((g) => ({g, key: gpuKey(g), read: byIndex[String(g.index)],
                                segs: plain ? [{key: "used", label: "In use", bytes: g.parts.used}, {key: "free", label: "Free", bytes: g.free}] : gpuSegs(g, eng)}));
  const isOpen = (r) => !plain && (one || r.key === open);
  const sum = (f) => map.reduce((a, g) => a + (f(g) || 0), 0);
  const total = sum((g) => g.total), used = sum((g) => g.total - (g.free || 0));
  const reading = live.state === "reading";
  // the key: each part's GB over all the GPUs
  const tot = {}, label = {};
  for (const r of rows) for (const s of r.segs) { tot[s.key] = (tot[s.key] || 0) + s.bytes; label[s.key] = s.label; }
  // the "All" row: what the System cards' GPU tiles used to carry - the server's own aggregates (its gpu_* readings
  // are the total, the mean of the loads, the hottest temperature), else the same over the per-card readings
  const agg = (k, how) => {
    const v = reads.map((r) => r[k]).filter((x) => x != null);
    if (!v.length) return null;
    return how === "avg" ? v.reduce((a, b) => a + b, 0) / v.length
         : how === "max" ? Math.max(...v) : v.reduce((a, b) => a + b, 0);
  };
  const all = {
    util: hw.gpu_util != null ? hw.gpu_util : agg("util", "avg"),
    power: hw.gpu_power != null ? hw.gpu_power : agg("power", "sum"),
    plim: hw.gpu_power_limit != null ? hw.gpu_power_limit : agg("power_limit", "sum"),
    temp: hw.gpu_temp != null ? hw.gpu_temp : agg("temp", "max"),
    rx: hw.gpu_pcie_rx_mb != null ? hw.gpu_pcie_rx_mb : agg("pcie_rx_mb", "sum"),
  };
  const pick = (k) => { const v = open === k ? null : k; setOpen(v); store.set("gpu-open", v); };
  // a metered cell (Load, Power): the number and unit over a 44px mini meter, which says what the old
  // "load"/"W" words said; a reading the card does not have is a "–" with the meter empty, same slot (ADDENDUM 8)
  const metered = (v, unit, frac, title) => html`<span class="r"><span class="cellm" title=${title}>
    <span>${v == null ? "–" : v}</span>${v == null ? null : html`<span class="u">${unit}</span>`}
    <span class="mini"><i style=${`width:${Math.max(0, Math.min(100, (frac || 0) * 100))}%`}></i></span></span></span>`;
  const cell = (v, unit, title) => html`<span class="r" title=${title}>${v == null ? html`<span class="muted">–</span>` : html`<span>${v}</span><span class="u">${unit}</span>`}</span>`;
  return html`<section class="card gpumap" aria-label=${one ? "What fills the GPU" : "GPUs"}>
    <div class="card__head"><span class="card__title">${one ? "What fills the GPU" : "GPUs"}</span>
      <span class="card__sub">${[gpuModelsLine(m), gpuLinkLine(m, reads),
                                 map.some((g) => g.measured === "start") ? "as measured at the start" : ""].filter(Boolean).join(" · ")}</span></div>
    ${one || plain ? null : html`<div class="legend legend--sm" onPointerLeave=${() => setFocus(null)}>
      ${GPU_PARTS.map((d) => d.key).concat(["free"]).filter((k) => tot[k] > 0).map((k) => html`
        <span class="legend__item" onPointerOver=${() => setFocus(k === "free" ? null : k)}>
          <i class=${`sw${k === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${k})`}></i>${label[k]} <b class="num">${gpuGb(tot[k])}</b></span>`)}</div>`}
    <div class="gtab" data-focus=${focus || undefined} onPointerLeave=${() => setFocus(null)}>
      <div class="ghead">${["GPU", "Memory", "Used GB", "Load", "Power", "Temp", "PCIe in"].map((x) => html`<span class="lbl">${x}</span>`)}</div>
      ${rows.map((r) => {
        const g = r.g, rd = r.read || {}, p = g.parts || {}, o = isOpen(r);
        // what this card is doing right now: a prompt borrows the pool's tail; the vision encoder borrows the pool itself
        const lentB = reading && !g.vision_lent && g.borrow > 0 && p.pool > 0 ? Math.min(g.borrow, p.pool) : 0;
        const lent = lentB && p.pool ? Math.min(100, (100 * lentB) / p.pool) : 0;
        const segTitle = (s) => s.key === "pool" && g.vision_lent
          ? `The vision encoder has ${gb(p.vision || g.lendable)} GB of it while it encodes`
          : s.key === "pool" && lentB ? `Reading a prompt: the pool lends it up to ${gb(lentB)} GB (hatched)`
          : `${s.label} · ${gpuGb(s.bytes)}`;
        const id2 = [differ ? gpuName(g) : "", gpuLayers(g)].filter(Boolean).join(" · ");
        const rtitle = [gpuAge(g) || (g.measured === "start" ? "split as measured at the start" : ""),
                        fold ? "open to see what fills it" : ""].filter(Boolean).join(" · ");
        const cells = html`
          <span class="grow__id"><b>${gpuLabel(g)}</b><span class="dim">${id2}</span></span>
          <span class="gbar" role="img" aria-label=${`${gpuLabel(g)}: ` + r.segs.map((s) => `${s.label} ${gpuGb(s.bytes)}`).join(", ") + (gpuAge(g) ? `, ${gpuAge(g)}` : "")}>
            ${r.segs.map((s) => html`<i data-k=${s.key} style=${`--gm-c:var(--gm-${s.key});width:${(100 * s.bytes) / (g.total || 1)}%`} title=${segTitle(s)}>
              ${s.key === "pool" ? html`<i class="gbar__lent" style=${`width:${lent}%`}></i>` : null}</i>`)}</span>
          <span class="r"><b>${gb(Math.max(0, g.total - (g.free || 0)))}</b><span class="dim"> / ${gb(g.total, 0)}</span></span>
          ${metered(rd.util == null ? null : fmt(rd.util), "%", rd.util / 100,
                    "The share of time a GPU kernel is running: 100% while an answer is written; the power says how hard it really works")}
          ${metered(rd.power == null ? null : fmt(rd.power), "W", rd.power_limit != null ? rd.power / rd.power_limit : null,
                    rd.power_limit != null ? `${fmt(rd.power)} W of a ${fmt(rd.power_limit)} W limit` : null)}
          <span class="r">${rd.temp == null ? html`<span class="muted">–</span>` : html`<span class=${heat(rd.temp)}>${fmt(rd.temp)}<span class="u">°C</span></span>`}</span>
          ${cell(rd.pcie_rx_mb == null ? null : mbps(rd.pcie_rx_mb), "MB/s",
                 rd.pcie_gen_max || rd.pcie_gen ? `PCIe Gen${rd.pcie_gen_max || rd.pcie_gen}${rd.pcie_width ? ` x${rd.pcie_width}` : ""}` : null)}`;
        return html`<div class="gpurow" key=${r.key}>
          ${fold ? html`<button type="button" class="grow" aria-expanded=${String(o)} title=${rtitle} onClick=${() => pick(r.key)}>${cells}</button>`
                 : html`<div class="grow" title=${rtitle}>${cells}</div>`}
          ${o ? html`<div class="gpurow__detail">${gpuDetail(g, r.segs, m)}</div>` : null}</div>`;
      })}
      ${one ? null : html`<div class="grow grow--tot">
        <span class="grow__id"><b>All</b><span class="dim"></span></span>
        <span class="gbar" style="visibility:hidden"></span>
        <span class="r"><b>${gb(used)}</b><span class="dim"> / ${gb(total, 0)}</span></span>
        ${cell(all.util == null ? null : fmt(all.util), "%", "the mean of the cards")}
        ${cell(all.power == null ? null : fmt(all.power), all.plim != null ? ` / ${fmt(all.plim)} W` : "W", "all cards together")}
        <span class="r" title="hottest card">${all.temp == null ? html`<span class="muted">–</span>` : html`<span class=${heat(all.temp)}>${fmt(all.temp)}<span class="u">°C</span></span>`}</span>
        ${cell(all.rx == null ? null : mbps(all.rx), "MB/s", "to the GPUs, all cards together")}</div>`}
    </div>
  </section>`;
}

// ------------------------------------------------------------------ the machine: the six-tile System strip
// (PROPOSAL change 8) GPU load, GPU power, PCIe to the GPUs, CPU, RAM, disk read - a label, a value with its unit
// and a 24px sparkline, in six fixed tiles (6 across, 3 below 1020px, 2 on a phone), so no live value moves the
// strip. VRAM and GPU temperature are gone: the GPU table shows both per card and in its totals row. The sub
// lines the old hardware cards carried ("mean of 4 cards", cores and threads, "pinned for experts", the write
// rate) became the tile's tooltip; one unit and one precision a tile (M1's slots and mbps, GB at 1 decimal),
// and a reading the server does not send is a "–" in the slot.
// the CPU's name as a tooltip says it: no "(R)", no "(C)", no "@ 2.20GHz", no vendor in front of the brand
const cpuName = (name) => String(name || "").replace(/\((?:R|C)\)/gi, "").replace(/ ?\bCPU\b/i, "")
  .replace(/^\s*(intel|amd)\s+/i, "").replace(/\s*@.*$/, "").replace(/\s+/g, " ").trim();
const SYSTEM = [
  {key: "load", label: "GPU load", series: "gpu_util", max: 100,
   tip: "NVIDIA's counter: the share of time any GPU kernel is running. While Saguaro answers it reads 100% - between bursts of work the GPU waits (inside a kernel) for experts from RAM and the CPU. Power shows how hard it really works."},
  {key: "power", label: "GPU power", series: "gpu_power"},
  {key: "pcie", label: "PCIe to GPUs", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", series: "cpu", max: 100},
  {key: "ram", label: "RAM", series: "ram_used", tone: "info"},
  {key: "disk", label: "Disk read", series: "disk_read_mb", tone: "info"},
];
function System({m}) {
  const hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  const gpus = hw.gpus || [], multi = gpus.length > 1;
  const cards = multi ? `${fmt(gpus.length)} cards` : gpuModelsLine(m) || "the card";
  const gen = hw.gpu_pcie_gen_max || hw.gpu_pcie_gen;
  const link = gpuLinkLine(m, gpus);
  const v = {
    load: [hw.gpu_util == null ? null : fmt(hw.gpu_util), "%",
           [multi ? `mean of ${cards}` : cards, SYSTEM[0].tip].filter(Boolean).join(" · ")],
    power: [hw.gpu_power == null ? null : fmt(hw.gpu_power),
            hw.gpu_power_limit != null ? ` / ${fmt(hw.gpu_power_limit)} W` : "W",
            multi ? `all ${cards}` : cards],
    pcie: [hw.gpu_pcie_rx_mb == null ? null : mbps(hw.gpu_pcie_rx_mb), "MB/s",
           [link ? (multi ? `${link} on every card` : link) : "",
            gen && hw.gpu_pcie_gen && hw.gpu_pcie_gen < gen ? `waiting at Gen${hw.gpu_pcie_gen} between requests` : ""].filter(Boolean).join(" · ")],
    cpu: [hw.cpu == null ? null : fmt(hw.cpu), "%",
          [cpuName(st.cpu_name), st.cores ? `${fmt(st.cores)} cores` : "", st.threads ? `${fmt(st.threads)} threads` : ""].filter(Boolean).join(" · ")],
    ram: [hw.ram_used == null ? null : gb(hw.ram_used), hw.ram_total != null ? ` / ${gb(hw.ram_total, 0)} GB` : "GB",
          eng.ram_gb ? `${fmt(+eng.ram_gb, 1)} GB pinned for experts` : ""],
    disk: [hw.disk_read_mb == null ? null : mbps(hw.disk_read_mb), "MB/s",
           hw.disk_read_mb == null ? (st.psutil ? "" : "needs psutil (setup installs it)")
             : hw.disk_write_mb == null ? "" : `write ${fmt(hw.disk_write_mb, 1)} MB/s`],
  };
  const maxFor = {power: hw.gpu_power_limit, ram: hw.ram_total};
  return html`<h2 class="mon__h2">System</h2>
    <div class="sys">${SYSTEM.map((x) => {
      const [val, unit, tip] = v[x.key];
      return html`<div class="sys__tile" key=${x.key} title=${tip || null}><span class="lbl">${x.label}</span>
        <span class="tval"><span class="slot">${val == null ? "–" : val}</span>${unit ? html`<span class="u">${unit}</span>` : null}</span>
        <${Spark} values=${h[x.series]} max=${maxFor[x.key] || x.max} tone=${x.tone || ""}/></div>`;
    })}</div>`;
}
// the header's static model line (PROPOSAL change 8): "{model} · {quant} · {GPUs} · Saguaro {version}" - the
// old subtitle ("The model, its experts and this machine, live.") said nothing a live page needed. Every part
// is what the server reports; a part it does not report is left out, and while there are no metrics yet the
// line just keeps its height (the header has no other live text: the state is the pill, the figures the cards).
// Pure: a page-logic test can run it.
export function monitorModelLine(m) {
  const eng = (m || {}).engine || {};
  const {name, quant} = modelLabel(eng);
  const parts = [];
  if (quant) parts.push(quant);
  const gpus = gpuModelsLine(m);
  if (gpus) parts.push(gpus);
  if (eng.saguaro_version) parts.push(`Saguaro ${eng.saguaro_version}`);
  return {name: name || "", parts};
}

// ------------------------------------------------------------------ recent requests
const API_NAMES = {web: "Chat", openai: "OpenAI", anthropic: "Anthropic"};
const FINISH = {stop: ["ok", "Done"], length: ["ok", "Max tokens"], cancel: ["warn", "Stopped"], disconnect: ["warn", "Closed"], error: ["danger", "Error"]};
// the card's footer strip (PROPOSAL change 4): fixed label/value pairs replacing the one long sentence -
// "Since Sat 15:31 MST · Read 798k at 241 tok/s · Reused 115M · Written 441k at 51.0 tok/s · Loop guard 1
// repeated tool call"; the loop guard's full story (what it did about each loop) lives in that item's tooltip.
// Each item is {parts: [[text, bold], ...], title}; empty without a server history.  Pure: a page-logic test can run it.
export function totalsStrip(t, lg = {}) {
  if (!t || !t.requests) return [];
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  // the wall seconds during which at least one prompt was read / one answer written (read_s, decode_s): under
  // overlap the summed prompt_ms / decode_ms would add the same wall second once per chat (an older server: ms only)
  const readS = t.read_s != null ? t.read_s : t.prompt_ms / 1000, writeS = t.decode_s != null ? t.decode_s : t.decode_ms / 1000;
  const out = [{parts: [["Since ", 0], [since, 1]]},
               {parts: [["Read ", 0], [compact(read), 1]]
                .concat(readS > 0 && read > 0 ? [[" at ", 0], [fmt(read / readS), 1], [" tok/s", 0]] : [])},
               {parts: [["Reused ", 0], [compact(t.reused), 1]]},
               {parts: [["Written ", 0], [compact(t.output_tokens), 1]]
                .concat(writeS > 0 && t.output_tokens > 0 ? [[" at ", 0], [fmt(t.output_tokens / writeS, 1), 1], [" tok/s", 0]] : [])}];
  // the loop guard: the loops it saw and what it did about them (/metrics' loop_guard_* counters, here only; the
  // request rows say where), or that it is off
  const did = [[lg.penalised, "cut with a short penalty"], [lg.thinking_closed, "closed the thinking"],
               [lg.stopped, "ended the answer"]].filter(([n]) => n > 0).map(([n, s]) => `${fmt(n)} ${s}`);
  // (and across turns: a tool call made again and again with the same result, a note after it)
  const tools = [lg.tool_repeats ? `${fmt(lg.tool_repeats)} repeated tool call${lg.tool_repeats === 1 ? "" : "s"} noted` : "",
                 lg.tool_blocked ? `${fmt(lg.tool_blocked)} blocked` : "",
                 lg.kept_going ? `${fmt(lg.kept_going)} kept going` : "",
                 lg.collapsed ? `${fmt(lg.collapsed)} prompt${lg.collapsed === 1 ? "" : "s"} without the repeats` : ""]
    .filter(Boolean).join(", ");
  const detail = [did.length ? `what it did: ${did.join(", ")}` : "", tools].filter(Boolean).join(" · ");
  if (lg.detected) out.push({parts: [["Loop guard ", 0], [fmt(lg.detected), 1], [lg.detected === 1 ? " loop seen" : " loops seen", 0]],
                             title: detail || "it watched every answer and cut nothing"});
  else if (lg.tool_repeats) out.push({parts: [["Loop guard ", 0], [fmt(lg.tool_repeats), 1], [" repeated tool call", 0]], title: detail || null});
  else if (tools) out.push({parts: [["Loop guard ", 0], [tools, 1]], title: detail || null});
  else if (lg.on === false) out.push({parts: [["Loop guard ", 0], ["off", 1]], title: "no answer is watched for repeated text"});
  return out;
}
const TotalsStrip = ({items}) => items.length ? html`<div class="foot">${items.map((it) => html`<span title=${it.title}>
  ${it.parts.map(([s, b]) => (b ? html`<b>${s}</b>` : s))}</span>`)}</div>` : null;
// the fixed Requests table (PROPOSAL change 4 + ADDENDUM 1/3): Prio | Time | Status | API | Prompt | Reused |
// Prefill | Output | Decode | VRAM hit | Took | Flags.  Status is a dot plus a word with no pill for a finished
// answer (the pill stays for the states that are not "Done"), API has its muted column, Reused is the share of
// the prompt the cache held (shorter and more telling than the count), Took is m:ss; the old Loop guard and
// Turbo badges moved into the fixed flags column.
function Requests({m}) {
  const requests = m.requests || [], kept = m.requests_kept == null ? requests.length : m.requests_kept;
  const rows = requests.slice(0, reqAll.on ? requests.length : 12);
  return html`<section class="card" aria-label="Recent requests">
    <div class="card__head"><span class="card__title">Recent requests</span>
      ${kept > 12 ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => { reqAll.on = !reqAll.on; emit(); }}>
        ${reqAll.on ? "Show fewer" : `Show all ${fmt(kept)}`}</button>` : null}</div>
    <div class=${`twrap${reqAll.on ? " is-all" : ""}`}><table class="t t-req num">
      <colgroup><col style="width:28px"/><col style="width:88px"/><col style="width:96px"/><col style="width:76px"/><col/>
        <col style="width:76px"/><col style="width:76px"/><col style="width:70px"/><col style="width:70px"/><col style="width:76px"/><col style="width:64px"/><col style="width:56px"/></colgroup>
      <thead><tr><th title="The queue level it answered at: H high, N normal, L low">P</th><th class="l">Time</th><th class="l">Status</th>
        <th class="l">API</th><th title="Prompt tokens the request sent">Prompt</th>
        <th title="Share of the prompt the conversation cache already held">Reused</th>
        <th title="New prompt tokens read per second (the reused ones not counted)">Prefill</th><th>Output</th>
        <th title="Answer tokens written per second">Decode</th>
        <th title="While writing the answer: the share of the routed experts that were already in VRAM">VRAM hit</th>
        <th title="Wall time from the request arriving to its last token">Took</th><th class="l">Flags</th></tr></thead>
      <tbody>${rows.length ? rows.map((r) => {
        const [tone, text] = FINISH[r.finish] || ["muted", r.finish || "–"];
        const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
        const pre = r.prefill_tok_s != null ? r.prefill_tok_s
          : r.prompt_ms > 0 && r.prompt_tokens > (r.reused || 0) ? (r.prompt_tokens - (r.reused || 0)) / (r.prompt_ms / 1000) : null;
        return html`<tr key=${`${r.time}-${r.api || ""}-${r.output_tokens}`}>
          <td><${PrioBadge} p=${r.priority}/></td>
          <td class="l">${t}</td>
          <td class="l">${r.finish === "stop" ? html`<span class="dot d-ok"></span>${text}`
            : r.finish == null ? html`<span class="dot d-muted"></span>${text}`
            : html`<span class=${`badge badge--${tone}`}>${text}</span>`}</td>
          <td class="l muted">${API_NAMES[r.api] || r.api || "–"}</td>
          <td>${fmt(r.prompt_tokens)}</td>
          <td>${r.reused != null && r.prompt_tokens ? html`<span class="slot">${fmt((100 * r.reused) / r.prompt_tokens, 1)}</span><span class="u">%</span>` : "–"}</td>
          <td title="New prompt tokens read per second: its own wall time from the engine taking it to its first token (other chats reading at the same time slow it, and that shows here)">${fmt(pre)}</td>
          <td>${fmt(r.output_tokens)}</td>
          <td class="strong">${fmt(r.decode_tok_s, 1)}</td>
          <td>${r.hit_rate == null ? "–" : html`<span class="slot">${fmt(100 * r.hit_rate, 1)}</span><span class="u">%</span>`}</td>
          <td>${clock(r.duration_s)}</td>
          <td class="l"><${FlagsCell} x=${r}/></td></tr>`;
      }) : html`<tr><td colspan="12" class="l muted">No requests yet</td></tr>`}</tbody>
    </table></div>
    <${TotalsStrip} items=${totalsStrip(m.totals, m.loop_guard || {})}/>
  </section>`;
}

// ------------------------------------------------------------------ the conversations: one fixed table, one row per
// conversation (as Strata's UI did: a resumed turn renews its row, it is no new row).  Fixed columns from a
// <colgroup> (PROPOSAL change 4) with the priority badge (ADDENDUM 1) and the flags column (ADDENDUM 3):
// Prio | State | Conversation | Turns | Context | Cache | Output | tok/s | Time | Flags.  The meta line the old
// rows carried under the name became the Turns, Context and Cache columns; an idle row's age sits in the Time
// column ("47m"); a conversation written out to disk is an "On disk" row (ADDENDUM 5), visible, not gone.
// At most 5 rows show at once, active first, the rest behind "Show N more idle"; the order is the server's
// (active first, then by last turn), so it shifts only when a turn ends, never on a tick.
const CONV_STATES = {waiting: ["muted", "Waiting"], queued: ["muted", "Queued"], reading: ["info", "Reading"],
                     thinking: ["accent", "Thinking"], tool: ["warn", "Tool call"], writing: ["accent", "Writing"]};
// the row's state badge: the turn's own state, a stepped-aside turn "Paused" (ADDENDUM 2), an idle row "Idle",
// and an "On disk" conversation (ADDENDUM 5, from its state value) - always in the fixed 84px slot.
// Pure: a page-logic test can run it.
export function convState(c) {
  const t = c && c.turn;
  if (t) return t.paused_for_priority ? ["warn", "Paused", PAUSED_TIP] : (CONV_STATES[t.state] || ["muted", t.state || "–"]);
  return c.state === "on_disk"
    ? ["warn", "On disk", "written out to disk: dropped from RAM under pressure, its next turn reads it back"]
    : ["muted", "Idle", null];
}
// five rows at most, active first, then by last turn (the server's order); the rest wait behind the fold.
// Pure: a page-logic test can run it.
export function convFold(convs) {
  const all = convs || [];
  const run = all.filter((c) => c.turn), idle = all.filter((c) => !c.turn);
  const shown = run.concat(idle.slice(0, Math.max(0, 5 - run.length)));
  return {shown, more: shown.length < all.length ? all.slice(shown.length) : []};
}
function Conversations({m}) {
  const [show, setShow] = useState(false);
  const convs = (m.live || {}).conversations || [];
  if (!convs.length) return null;
  const {shown, more} = convFold(convs);
  const nRun = convs.filter((c) => c.turn).length;
  const row = (c) => {
    const t = c.turn;
    const [tone, text, btitle] = convState(c);
    const cache = (c.cache_vram_bytes || 0) + (c.cache_ram_bytes || 0);
    const pct = t && t.max_tokens ? Math.min(100, (100 * (t.generated || 0)) / t.max_tokens) : null;
    const speed = !t ? (c.decode_tok_s != null ? fmt(c.decode_tok_s, 1) : null)
      : t.state === "reading" ? (t.prefill_tok_s != null ? fmt(t.prefill_tok_s) : null)
      : t.paused_for_priority ? null : t.tok_s != null ? fmt(t.tok_s, 1) : null;
    return html`<tr class=${t ? "" : "is-idle"} key=${c.id}>
      <td><${PrioBadge} p=${c.priority}/></td>
      <td class="l"><${StateBadge} tone=${tone} text=${text} title=${btitle}/></td>
      <td class="l"><span class="ell"><b class="cid">#${c.id}</b>${c.words ? c.words.replace(/^"/, "")
        : API_NAMES[c.api] || c.api || ""}</span></td>
      <td>${fmt(c.turns)}</td>
      <td>${c.context_used != null ? compact(c.context_used) : "–"}</td>
      <td>${cache ? html`<span class="slot">${gb(cache)}</span><span class="u">GB</span>` : "–"}</td>
      <td>${t ? html`<span class="cprog"><span class="nmeter" aria-hidden="true"><i style=${`width:${pct || 0}%`}></i></span><span
          class="slot w5">${compact(t.generated || 0)}</span></span>`
        : c.out_last != null ? html`<span class="muted">${fmt(c.out_last)} out</span>` : "–"}</td>
      <td class="strong" title=${!t ? `Idle: its last turn read ${c.read_tok_s == null ? "–" : `${fmt(c.read_tok_s)} tok/s`} and wrote ${c.decode_tok_s == null ? "–" : `${fmt(c.decode_tok_s, 1)} tok/s`}; ${fmt(c.tokens_read)} read, ${fmt(c.tokens_written)} written all told`
        : null}>${speed != null ? speed : "–"}</td>
      <td>${t ? (t.elapsed_s == null ? "–" : clock(t.elapsed_s))
        : c.idle_s != null ? html`<span class="muted">${agoShort(c.idle_s)}</span>` : "–"}</td>
      <td class="l"><${FlagsCell} x=${t || c}/></td></tr>`;
  };
  return html`<section class=${`card${show && more.length ? " show-more" : ""}`} aria-label="Conversations">
    <div class="card__head"><span class="card__title">Conversations</span>
      <span class="card__sub">${`${nRun ? `${fmt(nRun)} active` : "none active"} · ${fmt(convs.length)} in slots or parked`}</span></div>
    <div class="twrap"><table class="t t-conv num">
      <colgroup><col style="width:28px"/><col style="width:100px"/><col/><col style="width:64px"/><col style="width:84px"/>
        <col style="width:76px"/><col style="width:120px"/><col style="width:76px"/><col style="width:76px"/><col style="width:56px"/></colgroup>
      <thead><tr><th title="Queue priority: H high, N normal, L low; – until the server reports one for the conversation itself">P</th>
        <th class="l">State</th><th class="l">Conversation</th><th title="Turns this conversation has had">Turns</th>
        <th title="Positions its context holds now">Context</th>
        <th title="What its K/V cache costs: in VRAM and streamed in RAM">Cache</th><th>Output</th>
        <th title="This conversation's own tokens per second (prompt tokens while it reads) - the engine's total is Decode above; an idle row shows its last turn's">tok/s</th>
        <th title="Running: time in this turn. Idle: time since its last turn">Time</th><th class="l">Flags</th></tr></thead>
      <tbody>${shown.map(row)}</tbody>
      ${more.length ? html`<tbody class="more-rows">${more.map(row)}</tbody>` : null}
    </table></div>
    ${more.length ? html`<button type="button" class="btn btn--secondary btn--sm more" aria-expanded=${String(show)}
      onClick=${() => setShow(!show)}>${show ? "Show fewer" : `Show ${fmt(more.filter((c) => !c.turn).length)} more idle`}</button>` : null}
  </section>`;
}

// the header pill (Monitor redesign 3): a state word and a count only, in a fixed-width slot (css .mon__acts
// .pill) - "Writing · 2 chats" / "Reading · 1 chat" / "Paused" / "Queued · 3" / "Idle" - the dot pulsing only
// while the engine works; the connection states keep sidebar.js's status wording. The wording never changes the
// header's geometry, and the state's own figures live in the Throughput and Now cards, once each.
function monitorPill(m) {
  const live = (m || {}).live || {};
  if (m && S.conn === "ok" && !S.reload && !S.switching && !S.updateWatch) {
    const chats = (n) => `${fmt(n || 1)} chat${(n || 1) === 1 ? "" : "s"}`;   // (a state this second old: never "0 chats")
    if (live.reading_n > 0 || live.state === "reading") return {tone: "info", text: `Reading · ${chats(live.reading_n)}`};
    if (live.state === "generating") {
      if (live.paused_for_priority && !live.writing) return {tone: "warn", text: "Paused"};
      return {tone: "accent", text: `Writing · ${chats(live.writing || live.active)}`};
    }
    if (live.paused_for_priority) return {tone: "warn", text: "Paused"};   // (an answer sat out: its turn is not up)
    if (live.queued > 0) return {tone: "warn", text: `Queued · ${fmt(live.queued)}`};
    if (live.state === "idle") return {tone: "muted", text: "Idle"};
  }
  return status(true);
}

// ------------------------------------------------------------------ the page
export function MonitorPage() {
  const m = S.metrics;
  const st = monitorPill(m), phone = isPhone();
  const copy = async () => {
    try { await copyText(await fetchReport(), true); toast("success", "Report copied", "Paste it into a GitHub issue - read it first."); }
    catch (e) { toast("error", "No report", e.message, 5000); }
  };
  // the header's static model line: what runs here, said once, and never rewritten by a tick
  const ml = monitorModelLine(m);
  return html`<main class="mon">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Monitor</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page">
      <div class="mon__head">
        <div><h1>Monitor</h1><p class="mon__model">${ml.name ? html`<b>${ml.name}</b>` : null}${ml.parts.length ? `${ml.name ? " · " : ""}${ml.parts.join(" · ")}` : ""}</p></div>
        <div class="mon__acts"><span class=${`pill pill--${st.tone}`} role="status"><i class="status__dot"></i>${st.text}</span>
          <button type="button" class="btn btn--secondary btn--sm" onClick=${copy}><${Icon} name="report" sm/>Copy report</button></div>
      </div>
      ${m ? html`
        <${Banners} m=${m}/>
        <div class="mon__top"><${Throughput} m=${m}/><${Now} m=${m}/></div>
        <${Conversations} m=${m}/>
        <${ContextCard} m=${m}/>
        <${Tiers} t=${m.tiers} eng=${m.engine || {}}/>
        <${GpuMap} m=${m}/>
        <${System} m=${m}/>
        <${Requests} m=${m}/>`
      : html`<div class="card mon__wait">${S.conn === "down" ? "The server is not reachable. It may be starting, or stopped."
                                        : S.conn === "key" ? "This server needs its API key: add it in Settings › Connect your tools."
                                        : S.conn === "unloaded" ? (waking()   // (P125n: nothing is polled off the card; the Load button is the one
                                            ? "Loading the model - a minute or two; the figures come back by themselves."
                                            : html`<span>Unloaded - this page asks nothing of it. The next message loads it, or load it here on purpose:</span>
                                                <button type="button" class="btn btn--secondary btn--sm" onClick=${() =>
                                                  loadNow().catch((e) => toast("error", "The model did not start", e.message, 6000))}><${Icon} name="refresh" sm/>Load it now</button>`)
                                        : "Waiting for the first reading…"}</div>`}
    </div></div>
  </main>`;
}
