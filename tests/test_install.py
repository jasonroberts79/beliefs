"""The installer against a recorded `claude` command and settings files in tmp_path, so no real
Claude Code config is touched."""

import json
import subprocess
from pathlib import Path

import pytest

from beliefs import install as installer
from beliefs.install import NAMES, PATHS, TOOLS, credential, install, server, uninstall

PROFILE = "the active Anthropic profile in ~/.config/anthropic"


class FakeClaude:
    """`claude mcp` with one user-scope entry: add fails when the name exists, remove fails when it does not."""

    def __init__(self, entry=None):
        self.entry, self.calls = entry, []

    def __call__(self, args):
        self.calls.append(args)
        verb, scope = args[0], args[1:3]
        assert scope == ["--scope", "user"]
        if verb == "remove":
            existed, self.entry = self.entry is not None, None
            return subprocess.CompletedProcess(args, 0 if existed else 1, "", "" if existed else "No MCP server")
        if self.entry is not None:
            return subprocess.CompletedProcess(args, 1, "", "MCP server beliefs already exists in user config")
        self.entry = json.loads(args[-1])
        return subprocess.CompletedProcess(args, 0, "", "")


@pytest.fixture(autouse=True)
def plain_env(monkeypatch):
    for k in (*PATHS, *NAMES):
        monkeypatch.delenv(k, raising=False)


def run(settings, claude, found=PROFILE):
    return install("/opt/bin/beliefs", claude, lambda: found, lambda: None, settings)


def allowed(settings):
    return json.loads(settings.read_text())["permissions"]["allow"]


def test_install_registers_the_command_for_every_project_and_allows_both_tools(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"theme": "dark", "permissions": {"allow": ["Bash(ls)"], "deny": ["Read(.env)"]}}))
    claude = FakeClaude()
    lines = run(settings, claude)
    assert claude.entry == {"type": "stdio", "command": "/opt/bin/beliefs", "args": ["serve"]}
    data = json.loads(settings.read_text())
    assert data["theme"] == "dark" and data["permissions"]["deny"] == ["Read(.env)"]
    assert data["permissions"]["allow"] == ["Bash(ls)", *TOOLS]
    assert f"credentials  {PROFILE}" in lines


def test_install_again_replaces_the_entry_and_adds_no_duplicate_rules(tmp_path):
    settings = tmp_path / "settings.json"
    claude = FakeClaude({"type": "stdio", "command": "uv", "args": ["run", "beliefs", "serve"]})
    run(settings, claude)
    run(settings, claude)
    assert claude.entry["command"] == "/opt/bin/beliefs"
    assert allowed(settings) == TOOLS


def test_the_server_gets_the_same_memory_and_profile_but_never_the_api_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    environ = {"BELIEFS_DB": "b.db", "BELIEFS_HOME": "~/mem", "ANTHROPIC_PROFILE": "work", "ANTHROPIC_API_KEY": "sk-x"}
    assert server("/opt/bin/beliefs", environ)["env"] == {
        "BELIEFS_DB": str((tmp_path / "b.db").resolve()),  # a relative path would follow each project's folder
        "BELIEFS_HOME": str((Path.home() / "mem").resolve()),
        "ANTHROPIC_PROFILE": "work",
    }


def test_install_refuses_settings_it_cannot_parse_before_changing_anything(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text("{ broken")
    claude = FakeClaude()
    with pytest.raises(SystemExit, match="not valid JSON"):
        run(settings, claude)
    assert claude.calls == [] and settings.read_text() == "{ broken"


def test_install_keeps_a_symlinked_settings_file_linked(tmp_path):
    real = tmp_path / "dotfiles" / "settings.json"
    real.parent.mkdir()
    real.write_text("{}")
    link = tmp_path / "claude" / "settings.json"
    link.parent.mkdir()
    link.symlink_to(real)
    run(link, FakeClaude())
    assert link.is_symlink() and allowed(real) == TOOLS


@pytest.mark.parametrize("found, says", [(None, "none found"), ("ANTHROPIC_API_KEY", "claude -p")])
def test_install_warns_about_a_missing_or_shared_credential_but_still_registers(tmp_path, found, says):
    claude = FakeClaude()
    lines = run(tmp_path / "settings.json", claude, found)
    assert says in next(line for line in lines if line.startswith("credentials"))
    assert claude.entry is not None


def test_install_stops_before_changing_anything_when_beliefs_is_not_on_path(tmp_path, monkeypatch):
    monkeypatch.setattr(installer.shutil, "which", lambda name: None)
    claude = FakeClaude()
    with pytest.raises(SystemExit, match="uv tool install"):
        install(None, claude, lambda: PROFILE, lambda: None, tmp_path / "settings.json")
    assert claude.calls == [] and not (tmp_path / "settings.json").exists()


def test_a_failed_claude_call_reports_what_claude_said(tmp_path):
    def broken(args):
        return subprocess.CompletedProcess(args, 1, "", "config is locked")

    with pytest.raises(SystemExit, match="config is locked"):
        run(tmp_path / "settings.json", broken)
    with pytest.raises(SystemExit, match="config is locked"):
        uninstall(broken, tmp_path / "settings.json")


def test_install_keeps_a_private_settings_file_private(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    settings.chmod(0o600)
    run(settings, FakeClaude())
    assert settings.stat().st_mode & 0o777 == 0o600


def test_uninstall_removes_the_entry_and_only_its_own_rules(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"permissions": {"allow": ["Bash(ls)"]}}))
    claude = FakeClaude()
    run(settings, claude)
    lines = uninstall(claude, settings)
    assert claude.entry is None and allowed(settings) == ["Bash(ls)"]
    assert lines[0] == "server       removed from Claude Code"


def test_uninstall_without_an_install_writes_nothing(tmp_path):
    lines = uninstall(FakeClaude(), tmp_path / "settings.json")
    assert not (tmp_path / "settings.json").exists()
    assert lines[:2] == ["server       was not registered with Claude Code", "permissions  none to remove"]


def test_credential_follows_the_sdk_chain(tmp_path, monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no profile under ~/.config/anthropic
    assert credential() is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert credential() == "ANTHROPIC_API_KEY"
