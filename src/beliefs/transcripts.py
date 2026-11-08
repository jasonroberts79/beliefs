"""Claude Code session transcripts: what the user typed before the agent called `observe`.

Claude Code appends every session to `<config>/projects/<folder>/<session>.jsonl`. Each `observe`
call appears there as a tool_use block with its exact statement, so a statement in the event log
can be found again without the server knowing which session it ran in.
"""

import json
import os
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

# ponytail: the checker sees the newest user words up to this many characters; summarize older turns past it.
BUDGET = 40_000
SLACK = timedelta(seconds=1)  # event timestamps are cut to whole seconds, transcript ones are not


def config_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def _when(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if b.get("type") == "text")


def _human(e: dict) -> bool:
    """Words the user typed. Tool results, compaction summaries, task notifications and messages
    from other sessions are also `user` entries, but only typed prompts carry origin kind human."""
    return e.get("type") == "user" and (e.get("origin") or {}).get("kind") == "human" and not e.get("isMeta")


class Transcripts:
    """Every `observe` call that claimed the user's words, with what the user typed before it."""

    def __init__(self, root: Path | None = None):
        # statement -> [(when the agent called observe, the user's turns before that call)]
        self.calls: dict[str, list[tuple[datetime, tuple[str, ...]]]] = defaultdict(list)
        # ponytail: main sessions only; a subagent's observe calls live in <session>/subagents/*.jsonl.
        for path in sorted((root or config_dir() / "projects").glob("*/*.jsonl")):
            self._scan(path)

    def _scan(self, path: Path) -> None:
        turns: list[str] = []
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"human"' not in line and "__observe" not in line:
                    continue  # most lines are tool output; skip them before parsing
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a live session may be mid-write on its last line
                if _human(e):
                    turns.append(_text(e["message"]["content"]))
                elif e.get("type") == "assistant":
                    for b in e["message"]["content"]:
                        args = b.get("input") or {}
                        if (b.get("type") == "tool_use" and b.get("name", "").endswith("__observe")
                                and args.get("source_kind", "user_said") == "user_said"):
                            self.calls[args.get("statement")].append((_when(e["timestamp"]), tuple(turns)))

    def before(self, statement: str, ts: str) -> list[str] | None:
        """The user's turns before the latest call that sent `statement` by time `ts`, newest
        words within BUDGET, or None when no transcript has that call."""
        until = _when(ts) + SLACK
        found = [c for c in self.calls.get(statement, []) if c[0] <= until]
        if not found:
            return None
        turns, kept, size = max(found)[1], [], 0
        for t in reversed(turns):
            if size + len(t) > BUDGET:
                if size < BUDGET:
                    kept.append(t[len(t) - (BUDGET - size):])  # the tail of the turn that overflows
                break
            kept.append(t)
            size += len(t)
        return kept[::-1]
