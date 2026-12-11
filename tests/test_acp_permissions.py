"""Tests for OpenCode ACP permission config overlay and tool_call guard."""

from __future__ import annotations

from ambient_talk.agents.acp_transport import (
    is_readonly_tool_call,
    opencode_ask_config,
    opencode_no_tools_config,
    opencode_readonly_tools_config,
)


def test_opencode_ask_config_uses_singular_permission_map():
    cfg = opencode_ask_config()
    assert "permission" in cfg
    assert "permissions" not in cfg
    perm = cfg["permission"]
    assert perm["*"] == "ask"
    assert perm["read"]["*"] == "ask"
    assert perm["read"]["*.env.example"] == "allow"
    assert perm["read"]["*.env"] == "deny"
    assert perm["edit"]["*.env"] == "deny"


def test_opencode_no_tools_config_denies_all():
    cfg = opencode_no_tools_config()
    assert cfg == {"permission": {"*": "deny"}}


def test_opencode_readonly_tools_config_allows_reads_only():
    perm = opencode_readonly_tools_config()["permission"]
    assert perm["*"] == "deny"
    for tool in ("read", "grep", "glob", "list"):
        assert perm[tool]["*"] == "allow"
        assert perm[tool]["*.env"] == "deny"
        assert perm[tool]["*/.ssh/*"] == "deny"
    assert perm["webfetch"] == "allow"
    for denied in ("bash", "edit", "write", "task", "external_directory"):
        assert denied not in perm  # falls through to the deny-all "*"


def test_readonly_tool_call_detection():
    assert is_readonly_tool_call({"kind": "read", "locations": [{"path": "/a"}]})
    assert is_readonly_tool_call({"kind": "search", "rawInput": {"path": "/a"}})
    assert is_readonly_tool_call({"kind": "fetch", "rawInput": {"url": "https://example.com"}})
    assert not is_readonly_tool_call({"kind": "read", "locations": [{"path": "/home/u/.env"}]})
    assert not is_readonly_tool_call({"kind": "read", "locations": [{"path": "/home/u/.ssh/id_rsa"}]})
    assert not is_readonly_tool_call({"kind": "edit", "rawInput": {"filePath": "/a"}})
    assert not is_readonly_tool_call({"kind": "execute", "rawInput": {"command": "ls"}})
