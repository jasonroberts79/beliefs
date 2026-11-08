"""Install beliefs for one user: check credentials, fetch the embedding model, wire up Claude Code.

`beliefs install` runs from the `beliefs` command that `uv tool install` put on PATH. Running it
again replaces the earlier wiring, so it also repairs an install after the command moves.
"""

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from beliefs.store import HOME
from beliefs.transcripts import config_dir

NAME = "beliefs"
SOURCE = "git+https://github.com/jasonroberts79/beliefs"
TOOLS = [f"mcp__{NAME}__observe", f"mcp__{NAME}__recall"]  # named, so a tool added later still asks first
# Passed on to the server, because a Claude Code started from a desktop app never sees shell exports.
PATHS = ("BELIEFS_HOME", "BELIEFS_DB", "ANTHROPIC_CONFIG_DIR")  # absolute, since the server starts in each project
NAMES = ("BELIEFS_JUDGE_MODEL", "BELIEFS_SLEEP_MODEL", "ANTHROPIC_PROFILE")

Claude = Callable[[list[str]], subprocess.CompletedProcess]


def _claude() -> Claude:
    exe = shutil.which("claude")
    if exe is None:
        raise SystemExit("Claude Code's `claude` command is not on PATH, so beliefs has nothing to install into.")
    return lambda args: subprocess.run([exe, "mcp", *args], capture_output=True, text=True)


def credential() -> str | None:
    """Where the Anthropic SDK finds a credential, or None. The judge and sleep resolve it the same way."""
    import anthropic

    try:
        client = anthropic.Anthropic()
    except anthropic.AnthropicError as e:  # a profile that was named or pointed at, but is broken
        raise SystemExit(f"The Anthropic SDK could not load your profile: {e}")
    if client.api_key:
        return "ANTHROPIC_API_KEY"
    if client.auth_token:
        return "ANTHROPIC_AUTH_TOKEN"
    if client.credentials:
        where = os.environ.get("ANTHROPIC_CONFIG_DIR") or "~/.config/anthropic"
        return f"the {os.environ.get('ANTHROPIC_PROFILE') or 'active'} Anthropic profile in {where}"
    return None


def _credentials_line(found: str | None) -> str:
    if found is None:
        return ("none found, so observe fails until you run `ant auth login` to create an Anthropic profile, "
                "then run `beliefs install` again")
    if found == "ANTHROPIC_API_KEY":
        return ("ANTHROPIC_API_KEY, which Claude Code itself also bills in `claude -p` sessions, "
                "so an Anthropic profile is safer")
    return found


def _warm() -> None:
    from beliefs.store import default_embed  # downloads the model on first use

    default_embed(["warm up"])


def server(command: str, environ=os.environ) -> dict:
    """The user-scope MCP entry, carrying the variables set now so the server reads the same memory
    and credentials as the CLI."""
    env = {k: str(Path(environ[k]).expanduser().resolve()) for k in PATHS if environ.get(k)}
    env |= {k: environ[k] for k in NAMES if environ.get(k)}
    return {"type": "stdio", "command": command, "args": ["serve"], **({"env": env} if env else {})}


def _load(settings: Path) -> dict:
    if not settings.exists():
        return {}
    try:
        return json.loads(settings.read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"{settings} is not valid JSON ({e}), so beliefs left it alone. Fix it and run this again.")


def allow(settings: Path, add: bool) -> list[str]:
    """Add or remove the allow rules for the two tools. Returns the rules it changed."""
    data = _load(settings)
    rules = data.get("permissions", {}).get("allow", [])
    changed = [t for t in TOOLS if (t not in rules) == add]
    if not changed:
        return []
    data.setdefault("permissions", {})["allow"] = rules + changed if add else [r for r in rules if r not in TOOLS]
    target = settings.resolve()  # a dotfiles manager may symlink settings.json; keep the link
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".beliefs-tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    if target.exists():
        shutil.copymode(target, tmp)  # a settings file kept private stays private
    os.replace(tmp, target)
    return changed


def install(command: str | None = None, claude: Claude | None = None, credential=credential, warm=_warm,
            settings: Path | None = None) -> list[str]:
    command = command or shutil.which(NAME)
    if command is None:
        raise SystemExit(f"`{NAME}` is not on PATH. Install it with `uv tool install {SOURCE}`, "
                         "then run `uv tool update-shell` if uv says its bin folder is not on PATH.")
    claude = claude or _claude()
    settings = settings or config_dir() / "settings.json"
    _load(settings)  # refuse a broken settings file before changing anything
    lines = [f"command      {command}", f"credentials  {_credentials_line(credential())}"]
    warm()
    lines.append(f"model        ready in {HOME / 'models'}")
    claude(["remove", "--scope", "user", NAME])  # adding a name twice fails, so replace any earlier entry
    r = claude(["add-json", "--scope", "user", NAME, json.dumps(server(command))])
    if r.returncode:
        raise SystemExit(f"`claude mcp add-json` failed: {(r.stderr or r.stdout).strip()}")
    lines.append("server       registered with Claude Code for every project")
    allow(settings, add=True)
    lines.append(f"permissions  observe and recall run without asking, set in {settings}")
    return [*lines, "", "Restart any running Claude Code session to load the server."]


def uninstall(claude: Claude | None = None, settings: Path | None = None) -> list[str]:
    claude = claude or _claude()
    settings = settings or config_dir() / "settings.json"
    r = claude(["remove", "--scope", "user", NAME])
    removed = r.returncode == 0
    if not removed and "No MCP server" not in r.stderr + r.stdout:
        raise SystemExit(f"`claude mcp remove` failed: {(r.stderr or r.stdout).strip()}")
    rules = allow(settings, add=False)
    return [
        f"server       {'removed from' if removed else 'was not registered with'} Claude Code",
        f"permissions  {'removed from ' + str(settings) if rules else 'none to remove'}",
        "",
        f"Your memory stays in {HOME}, so delete that folder to forget everything.",
        f"Run `uv tool uninstall {NAME}` to remove the command.",
    ]
