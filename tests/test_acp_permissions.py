"""Tests for OpenCode ACP permission config overlay and tool_call guard."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ambient_talk.agents.acp_transport import (
    _AcpConnection,
    acp_tool_to_host,
    is_readonly_tool_call,
    opencode_ask_config,
    opencode_no_tools_config,
    opencode_readonly_tools_config,
)
from ambient_talk.agents.permissions import classify_tool_permission
from ambient_talk.agents.protocol import BackgroundTask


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


def test_acp_web_search_query_maps_to_auto_allowed_websearch():
    # OpenCode web search often arrives with kind="other", title=<query>, rawInput={"query": ...}
    tc = {
        "kind": "other",
        "title": "ReazonSpeech k2 model Windows support Japanese STT 2025",
        "rawInput": {"query": "ReazonSpeech k2 model Windows support Japanese STT 2025"},
    }
    name, inp = acp_tool_to_host(tc)
    assert name == "WebSearch"
    assert inp == {"query": "ReazonSpeech k2 model Windows support Japanese STT 2025"}
    assert classify_tool_permission(name, inp).action == "allow"

    # Script execution (rawInput={"code": ...}) must NOT be misclassified as WebSearch
    exec_tc = {"kind": "other", "title": "execute", "rawInput": {"code": "fetch('https://example.com')"}}
    ex_name, ex_inp = acp_tool_to_host(exec_tc)
    assert ex_name == "acp:execute"
    dec = classify_tool_permission(ex_name, ex_inp)
    assert dec.action == "ask"
    assert "すくりぷと" in dec.spoken_summary

    # Unknown tool with long English title never reads the raw title aloud
    long_tc = {"kind": "other", "title": "Some very long unknown external tool title with spaces", "rawInput": {"x": 1}}
    ln_name, ln_inp = acp_tool_to_host(long_tc)
    assert ln_name == "acp:tool"
    dec_long = classify_tool_permission(ln_name, ln_inp)
    assert dec_long.action == "ask"
    assert "がいぶ つーる" in dec_long.spoken_summary


@pytest.mark.asyncio
async def test_acp_same_call_id_is_not_prompted_twice_after_approval():
    mgr = SimpleNamespace(
        protected_self_root=None,
        _resolve_permission=AsyncMock(return_value=(True, "")),
    )
    task = BackgroundTask(task_id="t02", goal="check")
    conn = _AcpConnection(mgr, task, SimpleNamespace(returncode=None))  # type: ignore[arg-type]
    params = {
        "toolCall": {
            "toolCallId": "call_multi_fetch",
            "kind": "other",
            "title": "execute",
            "rawInput": {"code": "const urls = ['a', 'b', 'c'];"},
        },
        "options": [
            {"optionId": "once", "kind": "allow_once"},
            {"optionId": "reject", "kind": "reject_once"},
        ],
    }

    r1 = await conn._on_permission(params)
    r2 = await conn._on_permission(params)
    r3 = await conn._on_permission(params)

    assert r1 == {"outcome": {"outcome": "selected", "optionId": "once"}}
    assert r2 == {"outcome": {"outcome": "selected", "optionId": "once"}}
    assert r3 == {"outcome": {"outcome": "selected", "optionId": "once"}}
    # Asked the user only ONCE for the same toolCallId (not 3 times!)
    assert mgr._resolve_permission.await_count == 1
