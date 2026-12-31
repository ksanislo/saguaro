#pragma once
// include/saguaro/json_depth.hpp - PLAN-engine-json-depth-146: how deep a JSON document the engines'
// own parsers descend.  Every engine-side reader is a recursive descent - strata_fmt's json_parse (the
// --settings-file / --facts / .strata manifest / host-config reader), the wire codecs' JsonParse (a
// peer's frame header), and the dmtp and loop_adapter loaders' readers (a checkpoint's JSON) - one
// stack frame per nesting level, and a document nested past the stack dies of a SIGSEGV no handler
// catches: the plan's CPU probes crashed all four at 100K levels (10 MB of "[...]" - inside every
// input cap that exists).  ONE limit, ONE constant: deeper than kMaxJsonDepth levels a document is
// the parser's own error (its refusal, its message), never a crash.  The client's HTTP body never
// reaches these: Python's json.loads raises RecursionError first and serve/server.py answers it with
// a 400; these limits are the engine's own backstop for the files and frames it reads.  256 levels:
// no config, frame or checkpoint header in the tree nests past a few dozen (the plan's number).
namespace maya {

/// The deepest JSON document any engine-side parser descends into (a container's level; the root
/// value is level 1).  A document deeper than this is refused by the parser, not parsed.
inline constexpr int kMaxJsonDepth = 256;

}  // namespace maya
