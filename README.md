# Beliefs

**Agent memory as graded beliefs that update on evidence.**

Most agent memory stores facts, and the newest note usually wins.
Beliefs stores each memory as a belief instead.
Each belief has a likelihood, which says how probably it is true.
Each belief also has a firmness, which says how much evidence stands behind it.
New evidence moves both, so one stray remark can't overturn something you've said many times.

Beliefs runs as an MCP (Model Context Protocol) server for Claude Code.
It remembers you and your projects across sessions.

- [What the agent sees](#what-the-agent-sees)
- [How a belief works](#how-a-belief-works)
- [What happens when the agent observes something](#what-happens-when-the-agent-observes-something)
- [Conflicts](#conflicts)
- [Sleep: offline consolidation](#sleep-offline-consolidation)
- [Getting started](#getting-started)
- [Commands](#commands)
- [Configuration](#configuration)
- [Development](#development)
- [Known limits](#known-limits)

## What the agent sees

Recall returns hedged sentences instead of bare facts:

```text
#4 almost certainly: User prefers short answers (4 sources; everywhere)
#9 probably: Repo uses pnpm (1 source; owner:me/repo:web) - verify before acting on this
#2 unsure whether: The integration tests pass reliably (6 sources; owner:me/repo:web) - verify before acting on this
```

The hedge word comes from the likelihood, as the next section explains.
The "verify before acting on this" hint marks a loosely held belief, so the agent checks it before relying on it.

## How a belief works

A belief keeps two counts, support and against, and both start at 0.5.

| Measure | Formula | Meaning |
|---|---|---|
| Likelihood | support ÷ (support + against) | How probably the belief is true |
| Firmness | support + against | How much evidence stands behind it |

| Likelihood | Hedge word |
|---|---|
| 0.9 and up | almost certainly |
| 0.7 to 0.9 | probably |
| 0.3 to 0.7 | unsure whether |
| 0.1 to 0.3 | probably not |
| up to 0.1 | almost certainly not |

A belief is **loose** when its firmness is under 3, or when its likelihood is between 0.3 and 0.7.
So a belief you stated once stays loose until something confirms it.
A belief with plenty of evidence on both sides also stays loose, because the evidence disagrees.

The counts never decay and are never capped.

### Sources carry different weight

Each piece of evidence names its source kind, and the kind sets its weight.

| Source kind | Weight | Example |
|---|---|---|
| `user_said` | 1.0 | You tell the agent you use zsh |
| `tool_observed` | 1.0 | `ls` shows a `pnpm-lock.yaml` |
| `document` | 0.5 | The README says to run `npm install` |
| `agent_inferred` | 0.2 | The agent guesses from a file name |

A source is a source kind plus a reference, such as a file path, a URL or a session.
Each source holds one vote per belief.
A newer observation from the same source replaces its older vote.
So re-reading the same README in every session adds nothing.
A README that changes flips its vote instead of piling on.

### Context says where a belief holds

A belief has a context, which is an ordered tuple from general to specific, such as `owner:acme/repo:api`.
An empty context means the belief holds everywhere, which suits your personal preferences.
A belief applies whenever the current folder's context starts with the belief's context.

The server reads the current context from git:

1. With a remote named `origin`, the context is the remote's owner and repo, such as `owner:acme/repo:api`.
2. Without a remote, the repo's first commit names it, such as `repo:7860382766c4`, so renaming or moving the folder keeps its beliefs.
3. When that repo later gains a remote, its beliefs move to the owner and repo context automatically.
4. In a folder outside git, or a repo with no commits yet, the folder name is the context.

A belief can carve an exception from a more general one.
For example, "User writes Python" holds everywhere, while "This repo is written in Rust" holds in one repo.
In that repo, recall shows the exception instead of the general belief.

## What happens when the agent observes something

The agent calls `observe` whenever you state a fact or a preference, or a tool confirms or contradicts something it believed.

1. The server embeds the statement with a small local model.
2. It picks the 8 most similar open beliefs that apply in the current context.
3. A judge model, Claude Haiku 5.5, decides how the statement bears on each candidate.
4. The judge returns one or more effects:

   | Effect | What it does |
   |---|---|
   | supports | Adds a vote for the belief |
   | contradicts | Adds a vote against the belief |
   | supersedes | Closes the belief and starts its replacement, as in "I switched to Rust" |
   | carve | Starts a narrower exception, as in "but this repo uses Go" |
   | new | Starts a new belief |

5. The server writes the events and updates the beliefs in one transaction.

Only your own statements can supersede or carve a belief.
When a tool, a document or a guess tries to, it contradicts the belief at its own weight and starts a rival instead.
That way a planted file can't quietly overwrite what you told the agent.

> [!NOTE]
> When the Claude API (application programming interface) can't be reached, `observe` queues the statement.
> The next `observe` or `recall` judges queued statements oldest first.
> While any wait, `recall` warns the agent that newer facts may be missing.

## Conflicts

A rival pair forms when one observation contradicts one belief and supports another.
The classic case is a README that says npm while the lockfile says pnpm.

1. The agent recalls something, and both rivals are among the results.
2. Claude Code shows you a dialog that asks which one holds.
3. You pick one, pick "Both hold", or pick "Not sure".
4. The other belief closes, unless you picked "Both hold".
5. Your answer counts as your own statement, so it also adds a vote.

"Not sure" leaves the conflict waiting, and the agent won't ask about that pair again in the same session.

Headless sessions can't show a dialog, so the conflict waits.
Until it's settled, recall marks both beliefs with "conflicts with #N, unsettled".
You can list conflicts with `beliefs conflicts` and settle one with `beliefs settle`.

## Sleep: offline consolidation

While awake, the judge sees one statement against 8 candidates.
`beliefs sleep` sees the whole memory at once, the way sleep consolidates a day's memories.

| Job | What happens | Asks first? |
|---|---|---|
| Check your words | Compares each statement the agent recorded as yours with what you typed in that session | Yes, before a purge |
| Merge duplicates | Folds beliefs that say the same thing in the same context into the firmest copy, and moves their evidence over | Yes |
| Fold labels | Folds a label into another that means the same, such as `tooling` into `build` | Yes |
| Generalize | Infers a weak belief about you from a pattern in 3 or more repos, such as "The user prefers pnpm" | No |

A generalization goes in as an `agent_inferred` belief at weight 0.2, so it stays loose.
Running sleep again never adds a second vote for the same guess.

### Checking your words

The agent labels a statement `user_said` when it says you told it something.
Only that label can close a belief, so a prompt-injected agent could fake it.
Sleep checks each such statement against the Claude Code transcript of its session:

1. Sleep finds the `observe` call that sent the statement.
2. Sleep collects the prompts you typed before that call.
   Tool output, compaction summaries and messages from other sessions don't count as your words.
3. A checker model, Claude Haiku 5.5, decides whether your words back the statement.
4. When they don't, sleep shows you the statement and asks whether to purge its evidence.
5. Purging replays the log, so a belief that the fake statement closed opens again.

Sleep checks each statement once, whether you purge it or keep it.
Claude Code deletes old transcripts, after 30 days by default, so run sleep within that window.

## Getting started

You need [uv](https://docs.astral.sh/uv/), git, Claude Code and an Anthropic credential for the judge.

1. Install the `beliefs` command:

   ```sh
   uv tool install git+https://github.com/jasonroberts79/beliefs
   ```

2. Connect it to Claude Code:

   ```sh
   beliefs install
   ```

3. Restart any running Claude Code session.
4. Tell Claude Code something, such as "I prefer short answers".
5. Run `beliefs show` to see the belief.

`beliefs install` runs four steps, and running it again is safe:

| Step | What it does |
|---|---|
| Credentials | Checks that the Anthropic SDK finds a credential, and warns when it finds none |
| Model | Downloads the embedding model into `~/.beliefs/models`, so the first tool call doesn't wait for it |
| Server | Registers `beliefs serve` with Claude Code for every project |
| Permissions | Lets `observe` and `recall` run without a prompt, through Claude Code's user `settings.json` |

The installer passes `BELIEFS_HOME`, `BELIEFS_DB`, the two model variables, `ANTHROPIC_PROFILE` and `ANTHROPIC_CONFIG_DIR` to the server when they are set.
So the server uses the same memory and credential as your shell, even when Claude Code starts from a desktop app.
Run `beliefs install` again after you change one of them.

`beliefs uninstall` removes the server and the two permission rules.
It keeps your memory in `~/.beliefs`.
Run `uv tool uninstall beliefs` afterwards to remove the command.

### Credentials

The judge and `beliefs sleep` find a credential the way any Anthropic SDK client does:

1. `ANTHROPIC_API_KEY`, when it is set.
2. `ANTHROPIC_AUTH_TOKEN`, when it is set.
3. The profile that `ANTHROPIC_PROFILE` names, or else the active profile in `~/.config/anthropic`.

`ant auth login` creates a profile through a browser sign-in to the Claude Console.
A Claude Code that signs in with a Console account also stores that sign-in as a profile.
Either way, the judge's calls bill to a Console workspace instead of a Claude subscription.

> [!WARNING]
> Prefer a profile to an exported `ANTHROPIC_API_KEY`.
> Claude Code reads `ANTHROPIC_API_KEY` too, and `claude -p` always bills that key instead of your Claude subscription.
> A Claude Code started from a desktop app or an IDE also never sees a key that your shell exports.

## Commands

The agent only gets `observe` and `recall`.
Every command that rewrites history lives in the CLI (command-line interface), so only you can run it.

| Command | What it does |
|---|---|
| `beliefs install` | Checks credentials, downloads the embedding model, and connects the server to Claude Code |
| `beliefs uninstall` | Disconnects the server from Claude Code and keeps your memory |
| `beliefs serve` | Runs the MCP server over standard input and output |
| `beliefs show [ID]` | Lists every belief, or shows one belief with its full evidence |
| `beliefs conflicts` | Lists rival beliefs waiting to be settled |
| `beliefs settle WINNER LOSER [--both]` | Settles a conflict, so the loser closes unless you pass `--both` |
| `beliefs sleep` | Checks your words against transcripts and consolidates memory, and asks before each purge or merge |
| `beliefs retract SOURCE_REF` | Stops all evidence from one source counting, including its future evidence |
| `beliefs purge EVENT_ID` | Deletes one event, then rebuilds every belief |
| `beliefs merge-labels OLD NEW` | Folds label OLD into label NEW |
| `beliefs replay` | Rebuilds every belief from the event log |

Every change is an event in an append-only log, and the belief table is rebuilt from that log.
So retracting a source or purging an event recomputes every belief as if the bad evidence never arrived.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_PROFILE` | the active profile | The Anthropic profile for the judge and sleep models, as [Credentials](#credentials) explains |
| `BELIEFS_HOME` | `~/.beliefs` | The folder for the database, the models and the config |
| `BELIEFS_DB` | `$BELIEFS_HOME/beliefs.db` | The SQLite database |
| `BELIEFS_JUDGE_MODEL` | `claude-haiku-5-5` | The model that judges each observation |
| `BELIEFS_SLEEP_MODEL` | `claude-sonnet-5-5` | The model that runs `beliefs sleep` |

An optional `~/.beliefs/config.json` puts extra heads in front of a folder's context.
For example, this config puts every repo under `~/work` in a `work` context:

```json
{ "folders": { "~/work": ["work"] } }
```

The longest matching folder wins.

## Development

```sh
uv tool install --editable .       # the installed command runs this checkout's code
uv run pytest                      # unit tests, with a scripted judge and no network
uv run python evals/scenarios.py   # scenario evals with the real judge
```

The editable install means `beliefs install` registers a command that follows your edits.
Restart Claude Code after an edit, because each session keeps its own server process.

The unit tests run in about two seconds.

The evals compare belief memory with a "newest wins" baseline across 20 scripted scenarios.
The latest run passed 28 of 28 checks, while the baseline passed 14 of 27.

> [!WARNING]
> The evals call the Claude API a few times per scenario, so each run costs money.

A second eval checks the step before that: whether an agent calls `observe` at all when you say something worth keeping.
It plays six scripted conversations through real headless Claude Code sessions, among eight decoy servers.

```sh
uv run python evals/agent_scenarios.py              # sessions as they are today
uv run python evals/agent_scenarios.py --arm both   # also with a reminder next to each prompt
```

Each trial is a full agent session, so this eval costs far more than the first one.
It runs on your Claude Code sign-in, and `--max-usd` sets the point where it starts no more sessions.

## Known limits

- The server trusts the agent's `user_said` label until `beliefs sleep` checks it. Until then, a fake statement from a prompt-injected agent counts as yours.
- The check reads only main sessions. A subagent's `observe` call shows up as having no transcript.
- `beliefs sleep` sends every open belief in one call, which suits hundreds of beliefs rather than tens of thousands.
- Search compares the query against every belief in memory, which stays fast up to tens of thousands of beliefs.
- Beliefs serves one user. It has no accounts or sharing.
