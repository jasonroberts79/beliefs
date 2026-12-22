# Beliefs

Agent memory as graded beliefs, served to Claude Code over MCP (Model Context Protocol). `README.md` explains the belief model; read it before changing behaviour.

## Checks

- `uv run pytest` runs offline in about two seconds. Run it after every change.
- `uv run python evals/scenarios.py` calls the real Claude API and costs money. Run it after changing a prompt in `judge.py` or the planning in `Store._plan`, then compare the pass counts with the ones in `README.md`.
- `uv run python evals/agent_scenarios.py` runs full Claude Code sessions and costs far more. Ask the user before running it. It is the check for a change to `GUIDE` or a tool description in `server.py`.

## Invariants

These are the user's design decisions. Ask before changing one.

- **Event sourcing.** Every state change goes through `Store._record`, which appends an event and calls `_apply`. `_replay` runs the same `_apply`, so a new event kind needs an `_apply` branch and a test asserting that `replay()` reproduces the snapshot. `events` and `pending` are input, while `beliefs` and `votes` are the snapshot that replay rebuilds.
- **Trust.** Only `user_said` (the `STRONG` set) closes or overrides a belief. Other sources contradict at their weight and start a rival for the user to settle. A merge from `beliefs sleep` waits for the user's yes.
- **One vote per source.** A source is a `source_ref` plus a `source_kind`, and its latest vote on a belief replaces its earlier one.
- **No decay.** Counts are never decayed or capped.
- **Agent surface.** The MCP server exposes `observe` and `recall` only. Commands that rewrite history (retract, purge, replay, settle, merge, sleep) live in the CLI, so only the user runs them.

## Gotchas

- The MCP SDK is 2.x, where the server class is `mcp.server.mcpserver.MCPServer`.
- MCPServer runs sync tools on worker threads, so `Store.db` gives each thread its own SQLite connection. Open every write transaction through `Store._tx`.
- `reason` is the first field of `Verdict` so the judge reasons before it commits to effects. Keep it first.
- The judge turns transient API errors (connection, 429, 5xx) into `Unavailable`, which queues the statement. Every other error reaches the caller.
- Claude Code cancels elicitation in headless sessions, and `ask_user` treats a cancel as "settle later".
- The live memory is `~/.beliefs/beliefs.db`. Point `BELIEFS_DB` at a temporary file in every script and smoke test.
- `beliefs install` and `beliefs uninstall` edit the user's Claude Code config. In a smoke test, point `CLAUDE_CONFIG_DIR` and `BELIEFS_HOME` at temporary folders, and pass a fake `claude` in unit tests.
- The judge authenticates through the Anthropic SDK's credential chain. A profile in `~/.config/anthropic` works without `ANTHROPIC_API_KEY`, so a missing key does not mean a missing credential.

## Tests and evals

- Unit tests script the judge with `says(...)` and embed with `fake_embed`, which keeps them offline. Write new tests the same way.
- `evals/more_scenarios.py` was written black-box from the behaviour spec. When a scenario fails, fix the code. Change a scenario only when the user agrees the expected behaviour changed.
- `ponytail:` comments mark deliberate ceilings and name the upgrade path.
