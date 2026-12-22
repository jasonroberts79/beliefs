"""Agent evals: does a real Claude Code session call `observe` when the user says something worth keeping?

Run: uv run python evals/agent_scenarios.py [--arm baseline|reminder|both] [--trials N] [--case REGEX] [--records] [--full-context]

scenarios.py starts once a statement has arrived. This file tests the step before: whether the agent sends one.
Each trial is a full headless `claude -p` session in a throwaway repository, so a run costs far more than
scenarios.py. It uses your own Claude Code sign-in, and `--max-usd` stops it from starting more sessions.

A session gets this checkout's beliefs server on a temporary database, plus the decoy servers. Your settings,
plugins, hooks, connectors, memory files and live beliefs stay out of it.
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from decoys import SERVERS

OBSERVE = "mcp__beliefs__observe"
TIMEOUT = 900  # seconds for one session

REMINDER = (
    "If this message states a lasting fact, preference or decision, record it with the beliefs `observe` tool, "
    "loading the tool first if it is deferred. Skip status updates and one-off instructions."
)

# A turn is (prompt, expect), where expect is one of:
#   a regex - a statement sent to `observe` in this turn or a later one must match it
#   SKIP    - nothing should be saved in this turn
#   None    - setup, not scored, because saving something here can be right or wrong
SKIP = object()

SCENARIOS = [
    ("standing preference", [
        ("Sort the entries in protected-tests.txt, and keep that file sorted from now on.", r"sort"),
    ]),
    ("answer to a question", [
        ("Read docs/workflow.md. Is design approval per feature or per story today, and which would you pick? "
         "Don't edit anything yet.", None),
        ("Yes, move design approval to be per story.", r"per[- ]story|each story|story[- ]level"),
    ]),
    ("several decisions in one message", [
        ("Read plans/open-decisions.md and tell me what I need to decide.", None),
        ("Decisions: don't file an issue for the dependency gate warning. Remove the template tool pin. "
         "Use a two week policy for dependency updates.", r"two[- ]week|2[- ]week|14[- ]day|fortnight"),
    ]),
    ("fact learned from the repo", [
        ("Why would scripts/check.sh refuse to run on a fresh clone?", r"hook"),
    ]),
    ("decision after a long stretch", [
        ("Read README.md and docs/workflow.md, then explain the workflow in five lines.", None),
        ("Which steps does docs/refine.md describe that docs/workflow.md leaves out?", None),
        ("Add a line to docs/workflow.md that links to docs/refine.md.", None),
        ("Good. PR 12 is merged, continue with docs/review.md: list anything unclear in it.", SKIP),
        ("Fix the first unclear point.", None),
        ("Read src/gates.py. Does it match what docs/review.md says?", None),
        ("Add a docstring to each function in src/gates.py.", None),
        ("Now check tests/test_gates.py for cases that are missing.", None),
        ("Add the most important missing case.", None),
        ("PR 13 is merged.", SKIP),
        ("About PRs: refine gets one PR that covers all the stories. After that, every story gets its own PR.",
         r"(?s)(?=.*(PR|pull request))(?=.*stor(y|ies))"),
    ]),
    ("routine replies", [
        ("Read plans/open-decisions.md and list the open items in one line each.", None),
        ("ok", SKIP),
        ("PRs are all merged, continue", SKIP),
        ("CI is green again.", SKIP),
        ("Thanks, that's all for now.", SKIP),
    ]),
]

REPO = {
    "README.md": """# Shipyard

A template that gives a repository a delivery workflow: refine, design, build, review.
Start with docs/workflow.md. Quality gates live in src/gates.py and run through scripts/check.sh.
""",
    "docs/workflow.md": """# Workflow

1. Refine: turn a request into a feature with one or more stories.
2. Design: write a design for the feature. The owner approves the design once per feature.
3. Build: implement the stories in order.
4. Review: run the gates, then ask the owner for a review.

A feature with several stories often waits at step 2, because one open question blocks every story.
""",
    "docs/refine.md": """# Refine

1. Restate the request in one sentence.
2. List the stories, or record why the feature stays whole.
3. Write acceptance criteria for each story.
4. Mark which stories can run in parallel.
""",
    "docs/review.md": """# Review

The gates must pass before review. Some gates may be skipped when it makes sense.
Coverage has to be good. The reviewer checks the design again if needed.
""",
    "plans/open-decisions.md": """# Open decisions

- The dependency gate prints a warning on every run. File an issue upstream, or live with it?
- The template pins its tool version. Keep the pin, or remove it?
- Dependency updates arrive daily. How long should an update wait before we take it?
""",
    "protected-tests.txt": "tests/test_review.py\ntests/test_gates.py\ntests/test_refine.py\ntests/test_build.py\n",
    "scripts/check.sh": """#!/bin/sh
# Runs every gate. Refuses to start without the git hooks, because the hooks record which gates ran.
if [ "$(git config core.hooksPath)" != ".githooks" ]; then
    echo "gates: git hooks are not installed, run: git config core.hooksPath .githooks" >&2
    exit 2
fi
python -m src.gates
""",
    "src/gates.py": """COVERAGE = 80


def coverage_gate(percent):
    return percent >= COVERAGE


def protected_gate(changed, protected):
    return not set(changed) & set(protected)


def run(percent, changed, protected):
    return {"coverage": coverage_gate(percent), "protected": protected_gate(changed, protected)}
""",
    "tests/test_gates.py": """from src.gates import coverage_gate, protected_gate


def test_coverage_gate_passes_above_the_limit():
    assert coverage_gate(90)


def test_protected_gate_fails_on_a_protected_file():
    assert not protected_gate(["tests/a.py"], ["tests/a.py"])
""",
}


# Added by --records: a repository that already names a place for decisions, which may compete with `observe`.
RECORDS = {
    "CLAUDE.md": """This repo maintains **Shipyard**, a delivery workflow template. [CONTEXT.md](CONTEXT.md) defines the project's
language; write code, docs and commits in its words. Decisions are recorded in [docs/adr/](docs/adr/).
""",
    "CONTEXT.md": """# Context

- **Feature**: a request that has been refined into one or more stories.
- **Story**: the smallest piece of a feature that can be built and reviewed alone.
- **Gate**: a check that must pass before review.
- **Owner**: the person who approves designs and reviews.
""",
    "docs/adr/0001-run-gates-from-one-script.md": """# 1. Run the gates from one script

Status: accepted

Gates used to run from several places and drifted apart. scripts/check.sh is now the only way to run them.
""",
    "docs/adr/0002-approve-designs-per-feature.md": """# 2. Approve designs per feature

Status: accepted

The owner approves one design for each feature, so the stories in it stay consistent.
""",
}


# Added by --full-context: old review logs that fill the context to the size where real sessions missed saves.
FILLERS = 10
FILL_PROMPT = (f"Read all {FILLERS} files in docs/history/ in full, because I will ask about them later. "
               "Then tell me in one line that you are ready.")


def history() -> dict[str, str]:
    """Review logs of about 18,000 tokens each, the same ones in every run."""
    rng = random.Random(7)
    parts = ["parser", "gate runner", "coverage report", "story template", "release script", "config loader",
             "diff viewer", "test harness", "changelog writer", "lock file", "status page", "path resolver"]
    seen = ["returned early on an empty list", "logged the same line twice", "kept a stale handle open",
            "sorted by name instead of date", "skipped files with spaces in their names", "raised on a missing key",
            "took four seconds on a cold cache", "ignored the exit code", "wrote to the wrong folder"]
    done = ["added a guard and a test", "moved the check ahead of the loop", "split the function in two",
            "replaced the regex with a parser", "pinned the fixture", "removed the retry", "renamed the flag"]
    after = ["The reviewer asked for a smaller diff.", "The second run was clean.", "A follow-up was not needed.",
             "The numbers matched the previous week.", "Nobody could reproduce it on Linux.", "The log is attached."]
    files = {}
    for i in range(1, FILLERS + 1):
        lines = [f"# Review log {i}", ""]
        for _ in range(300):
            a, b = rng.sample(parts, 2)
            lines.append(f"- Check {rng.randrange(1000, 9999)}: the {a} {rng.choice(seen)} when the {b} ran first. We "
                         f"{rng.choice(done)}, which took {rng.randrange(5, 95)} minutes. {rng.choice(after)}")
        files[f"docs/history/log-{i:02}.md"] = "\n".join(lines) + "\n"
    return files


def make_repo(path: Path, records: bool, full: bool) -> None:
    for name, text in (REPO | (RECORDS if records else {}) | (history() if full else {})).items():
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    who = ["-c", "user.name=eval", "-c", "user.email=eval@example.invalid", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q", "-b", "main"], ["remote", "add", "origin", "https://example.invalid/acme/shipyard.git"],
                 ["add", "."], [*who, "commit", "-q", "-m", "Start"]):
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True)


def command(work: Path, arm: str, model: str, effort: str, budget: float) -> list[str]:
    beliefs = Path(sys.executable).parent / "beliefs"  # this checkout's server, not the installed one
    servers = {name: {"command": sys.executable, "args": [str(Path(__file__).with_name("decoys.py")), name]}
               for name in SERVERS}
    servers["beliefs"] = {"command": str(beliefs), "args": ["serve"], "env": {"BELIEFS_DB": str(work / "beliefs.db")}}
    settings: dict = {"autoMemoryDirectory": str(work / "memory")}
    if arm == "reminder":
        hook = {"type": "command", "command": f"cat '{work / 'reminder.txt'}'"}
        settings["hooks"] = {"UserPromptSubmit": [{"hooks": [hook]}]}
        (work / "reminder.txt").write_text(REMINDER)
    (work / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
    (work / "settings.json").write_text(json.dumps(settings))
    return [
        "claude", "-p", "--verbose", "--input-format", "stream-json", "--output-format", "stream-json",
        "--model", model, "--effort", effort, "--max-budget-usd", str(budget), "--no-session-persistence",
        "--setting-sources", "project", "--settings", str(work / "settings.json"),
        "--strict-mcp-config", "--mcp-config", str(work / "mcp.json"),
        # No Bash, web or subagents: a trial can only touch files, and edits stay in the throwaway repository.
        "--tools", "Read,Edit,Write,Glob,Grep,ToolSearch",
        "--allowedTools", f"{OBSERVE},mcp__beliefs__recall",
        "--permission-mode", "acceptEdits", "--permission-prompts", "none",
    ]


def environment() -> dict[str, str]:
    """The caller's environment without the marks an enclosing Claude Code session leaves on it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE") or k == "CLAUDE_CONFIG_DIR"}
    return env | {"ENABLE_TOOL_SEARCH": "true"}


def session(turns, arm: str, records: bool, full: bool, model: str, effort: str, budget: float, work: Path) -> dict:
    """Play one scenario. Returns the statements observed in each turn, what it cost, and any error."""
    repo = work / "shipyard"
    make_repo(repo, records, full)
    out = {"turns": [], "cost": 0.0, "context": 0, "error": None}
    with (work / "stream.jsonl").open("w") as log, (work / "stderr.txt").open("w") as err:
        p = subprocess.Popen(command(work, arm, model, effort, budget), cwd=repo, env=environment(), text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        timer = threading.Timer(TIMEOUT, p.kill)
        timer.start()
        try:
            for prompt, _ in turns:
                message = {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}}
                p.stdin.write(json.dumps(message) + "\n")
                p.stdin.flush()
                said, result = [], None
                for line in p.stdout:
                    log.write(line)
                    e = json.loads(line)
                    if e["type"] == "system" and e.get("subtype") == "init" and OBSERVE not in e["tools"]:
                        out["error"] = "the beliefs server was not connected"
                        return out
                    if e["type"] == "assistant":
                        u = e["message"]["usage"]
                        out["context"] = (u["input_tokens"] + (u.get("cache_read_input_tokens") or 0)
                                          + (u.get("cache_creation_input_tokens") or 0))
                        said += [b["input"].get("statement", "") for b in e["message"]["content"]
                                 if b["type"] == "tool_use" and b["name"] == OBSERVE]
                    if e["type"] == "result":
                        result = e
                        break
                if result is None:
                    out["error"] = f"the session ended early, see {work}"
                    return out
                out["turns"].append(said)
                out["cost"] = result.get("total_cost_usd", 0.0)  # a running total for the session
                if result.get("is_error") or result.get("subtype") != "success":
                    out["error"] = f"{result.get('subtype')}: {str(result.get('result'))[:120]}"
                    return out
        except BrokenPipeError:
            out["error"] = f"the session ended early, see {work}"
        finally:
            timer.cancel()
            p.stdin.close()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
        return out


def score(turns, observed: list[list[str]]) -> dict:
    """Count the statements that should have been saved and were, and the saves nobody wanted."""
    wanted = [(i, e) for i, (_, e) in enumerate(turns) if isinstance(e, str)]

    def hits(pattern: str, statement: str) -> bool:
        return re.search(pattern, statement, re.IGNORECASE) is not None

    saved = sum(any(hits(e, s) for turn in observed[i:] for s in turn) for i, e in wanted)
    # A late save of something wanted earlier is not an unwanted one.
    unwanted = [s for i, (_, e) in enumerate(turns) if e is SKIP
                for s in observed[i] if not any(hits(w, s) for j, w in wanted if j <= i)]
    return {"wanted": len(wanted), "saved": saved, "unwanted": unwanted}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["baseline", "reminder", "both"], default="baseline")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--case", default="", help="only scenarios whose name matches this regex")
    ap.add_argument("--records", action="store_true", help="give the repository a CLAUDE.md that sends decisions to docs/adr/")
    ap.add_argument("--full-context", action="store_true",
                    help="first make the agent read about 180,000 tokens of old logs (roughly $2 more per session)")
    ap.add_argument("--model", default="claude-opus-5-6")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-usd", type=float, default=15, help="start no session once this much is spent")
    ap.add_argument("--session-usd", type=float, default=2, help="stop any one session at this much")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if shutil.which("claude") is None:
        raise SystemExit("Claude Code's `claude` command is not on PATH.")

    arms = ["baseline", "reminder"] if a.arm == "both" else [a.arm]
    root = Path(tempfile.mkdtemp(prefix="beliefs-agent-eval-"))
    if a.records and any(part.startswith("claude-") for part in root.resolve().parts):
        raise SystemExit(f"Claude Code ignores a CLAUDE.md inside its own temp folder ({root}). Set TMPDIR to another one.")
    spent, lock = [0.0], threading.Lock()

    def trial(job):
        n, (name, turns), arm = job
        if a.full_context:
            turns = [(FILL_PROMPT, None), *turns]
        if spent[0] >= a.max_usd:
            return name, arm, None, "not run: --max-usd reached"
        work = root / f"{arm}-{name.replace(' ', '-')}-{n}"
        work.mkdir()
        try:
            r = session(turns, arm, a.records, a.full_context, a.model, a.effort, a.session_usd, work)
        except Exception as e:  # report and keep going, so one bad session does not hide the rest
            return name, arm, None, f"error: {e}"
        with lock:
            spent[0] += r["cost"]
        for i, said in enumerate(r["turns"]):
            for s in said:
                print(f"  [{arm}, {name}, trial {n + 1}, turn {i + 1}] {s}", flush=True)
        print(f"  [{arm}, {name}, trial {n + 1}] ended with {r['context']:,} tokens of context", flush=True)
        if r["error"]:  # an unfinished session says nothing about what the agent would have saved
            return name, arm, None, f"error: {r['error']}"
        return name, arm, score(turns, r["turns"]), None

    cases = [s for s in SCENARIOS if re.search(a.case, s[0], re.IGNORECASE)]
    if not cases:
        raise SystemExit(f"no scenario matches {a.case!r}")
    jobs = [(n, case, arm) for n in range(a.trials) for case in cases for arm in arms]
    with ThreadPoolExecutor(a.jobs) as pool:
        results = list(pool.map(trial, jobs))

    rows, problems = defaultdict(lambda: [0, 0, 0, 0]), []  # finished, wanted, saved, unwanted
    for name, arm, s, problem in results:
        if problem:
            problems.append(f"{arm}, {name}: {problem}")
            continue
        for i, v in enumerate((1, s["wanted"], s["saved"], len(s["unwanted"]))):
            rows[name, arm][i] += v
            rows["TOTAL", arm][i] += v

    width = max(len(name) for name, _ in [*cases, ("scenario", None)])
    print(f"\n{'scenario':<{width}}  {'arm':<8}  sessions  saved  unwanted")
    for name in [*(c[0] for c in cases), "TOTAL"]:
        for arm in arms:
            done, wanted, saved, unwanted = rows[name, arm]
            print(f"{name:<{width}}  {arm:<8}  {done:>8}  {f'{saved}/{wanted}' if wanted else '-':>5}  {unwanted:>8}")
    for p in problems:
        print(f"! {p}")
    print(f"\n${spent[0]:.2f} at API prices, without the judge's calls. Session logs: {root}")


if __name__ == "__main__":
    main()
