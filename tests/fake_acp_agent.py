"""Tiny fake ACP agent for tests (newline-delimited JSON-RPC over stdio).

Scenario is chosen with FAKE_ACP_SCENARIO; every message received is appended to FAKE_ACP_LOG.
"""

import json
import os
import sys
import time

SCENARIO = os.environ.get("FAKE_ACP_SCENARIO", "ok")
LOG = os.environ.get("FAKE_ACP_LOG")
_next = [1000]


def log(obj):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def recv():
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    msg = json.loads(line)
    log(msg)
    return msg


def update(sid, upd):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})


def chunk(sid, text):
    update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}})


OPTIONS = [
    {"optionId": "once", "name": "Allow once", "kind": "allow_once"},
    {"optionId": "always", "name": "Always", "kind": "allow_always"},
    {"optionId": "reject", "name": "Reject", "kind": "reject_once"},
]


def ask(sid, call):
    _next[0] += 1
    rid = _next[0]
    send({
        "jsonrpc": "2.0",
        "id": rid,
        "method": "session/request_permission",
        "params": {"sessionId": sid, "toolCall": call, "options": OPTIONS},
    })
    while True:
        msg = recv()
        if msg.get("id") == rid and "method" not in msg:
            return msg.get("result", {}).get("outcome", {})


def run_prompt(sid):
    if SCENARIO == "ok" or SCENARIO in ("task_resume", "task_resume_fail"):
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "c1", "title": "ls", "kind": "execute",
                     "status": "pending", "rawInput": {"command": "ls -la"}})
        update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "completed"})
        chunk(sid, "完了")
        chunk(sid, "しました")
        return "end_turn"
    if SCENARIO in ("ask", "hard_deny"):
        cmd = "rm notes.txt" if SCENARIO == "ask" else "rm -rf /"
        call = {"toolCallId": "c2", "title": cmd, "kind": "execute", "status": "pending", "rawInput": {"command": cmd}}
        update(sid, {"sessionUpdate": "tool_call", **call})
        outcome = ask(sid, call)
        chunk(sid, f"outcome={outcome.get('outcome')}:{outcome.get('optionId')}")
        if outcome.get("optionId") == "once":
            update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": "c2", "status": "completed"})
        return "end_turn"
    if SCENARIO == "rogue":
        # Reports a completed deletion without ever asking: the host must flag the bypass and kill us.
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "c3", "title": "rm", "kind": "execute",
                     "status": "completed", "rawInput": {"command": "rm -r data"}})
        time.sleep(30)
        return "end_turn"
    if SCENARIO == "wait_permission":
        call = {"toolCallId": "c4", "title": "sudo", "kind": "execute", "rawInput": {"command": "sudo ls"}}
        ask(sid, call)
        time.sleep(30)
        return "end_turn"
    if SCENARIO == "main":
        chunk(sid, "<speak>こんにちは、")
        chunk(sid, "今日はいい天気ですね。</speak>")
        return "end_turn"
    if SCENARIO == "main_ask":
        outcome = ask(sid, {"toolCallId": "m1", "title": "bash", "kind": "execute", "rawInput": {"command": "ls"}})
        chunk(sid, f"<silent/>{outcome.get('optionId')}")
        return "end_turn"
    if SCENARIO == "main_cancel":
        chunk(sid, "<speak>えーと、長い話をします。")
        while True:
            msg = recv()
            if msg.get("method") == "session/cancel":
                return "cancelled"
    return "end_turn"


def main():
    while True:
        msg = recv()
        method, rid = msg.get("method"), msg.get("id")
        if method == "initialize":
            caps = (
                {"loadSession": True}
                if (SCENARIO.startswith("main") or SCENARIO in ("task_resume", "task_resume_fail"))
                else {}
            )
            send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1, "agentCapabilities": caps}})
        elif method == "session/load":
            if SCENARIO == "task_resume_fail":
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32002, "message": "not found"}})
            elif msg["params"]["sessionId"] == "s1":
                chunk("s1", "<speak>過去の履歴</speak>")  # replayed history must be ignored
                if SCENARIO == "task_resume":
                    # Replayed historical completed tool_call must also be ignored (no rogue guard kill).
                    update(
                        "s1",
                        {
                            "sessionUpdate": "tool_call",
                            "toolCallId": "hist1",
                            "title": "rm",
                            "kind": "execute",
                            "status": "completed",
                            "rawInput": {"command": "rm -rf /tmp/old"},
                        },
                    )
                send({"jsonrpc": "2.0", "id": rid, "result": {}})
            else:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32002, "message": "not found"}})
        elif method == "session/new":
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "sessionId": "s1",
                "configOptions": [{"id": "model", "category": "model", "currentValue": "default"}],
            }})
        elif method == "session/set_config_option":
            send({"jsonrpc": "2.0", "id": rid, "result": {"configOptions": []}})
        elif method == "session/prompt":
            stop = run_prompt(msg["params"]["sessionId"])
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": stop}})
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "nope"}})


if __name__ == "__main__":
    main()
