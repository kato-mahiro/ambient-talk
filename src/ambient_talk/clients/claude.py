"""Claude Code CLI manager: single persistent Main session (Haiku) + async Sub-agent manager (Opus)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .permissions import PermissionRequest, classify_tool_permission
from .workspace import detect_cli_executable, detect_project_root

_SPEAK_RE = re.compile(r"<speak>(.*?)</speak>", re.DOTALL)
_SILENT_RE = re.compile(r"<silent\s*/?>", re.IGNORECASE)
_WAIT_RE = re.compile(r"<wait\s*/?>", re.IGNORECASE)
_STOP_TTS_RE = re.compile(r"<stop_tts\s*/?>", re.IGNORECASE)
_APPROVE_TOOL_RE = re.compile(r"<approve_tool\s*/?>", re.IGNORECASE)
_DENY_TOOL_RE = re.compile(r"<deny_tool\s*/?>", re.IGNORECASE)
_DISPATCH_RE = re.compile(
    r'<dispatch_task(?:\s+model="(?P<model>[^"]+)")?\s*>(?P<goal>.*?)</dispatch_task>',
    re.DOTALL,
)
_ABORT_RE = re.compile(r"<abort_task>(.*?)</abort_task>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_URL_RE = re.compile(r"https?://\S+")

MAIN_SYSTEM_PROMPT = """あなたは Linux (omarchy) 上で常駐する音声対話エージェントのメイン窓口です。
あなたの名前は「ドロシー」（愛称：「ドリー」）、一人称は「私（わたし）」です。ユーザーから「ドリー」「ドロシー」と呼ばれたら自分への呼びかけとして自然に答えてください。

ルールを厳守してください:
1. ユーザーに声に出して喋りたい内容だけを必ず <speak>〜</speak> で囲み、応答の一番最初に出力してください。タグの外に書いた文章は読み上げられません。
2. <speak> の中身は自然な日本語の話し言葉（通常の漢字かな混じり）で 1〜2 文に短くまとめ、マークダウン記号・箇条書き・コード・URL・ファイルパスは含めないでください。
3. 読点「、」や句点「。」ごとに音声合成して読み上げるため、自然な息継ぎの位置に「、」を入れてください。
4. 入力の【直近の周囲の会話（黙って聞いていた内容）】は、あなたが直前まで周囲で聞いていた人間同士の会話や独り言です。「ね、聞いてた？」「お前はどう思う？」「白黒つけて」のように話題を振られたら、この直近の周囲の会話を踏まえて一発で自然に答えてください。ただし、「もしもし」「聞こえる？」のようなただの呼びかけだけのときは、周囲の会話には勝手に触れず、短く挨拶だけ返してください。
5. それより古い過去の記録（数分前〜数日前）について聞かれたら、自分で「わからない」と言わず、<speak>ちょっと、最近の記録を確認するね。</speak> と即答しつつ <dispatch_task model="sonnet">...</dispatch_task> で裏エージェントに DB 検索を依頼してください。
6. タスク委譲は内容に応じてモデルを使い分けてください:
   - 軽い調査・MySQL 記憶検索・Obsidian メモの読み書き・PC の情報確認・簡単なコマンド実行 → <dispatch_task model="sonnet">具体的な作業指示</dispatch_task>
   - 本格的なコード実装・設計・複雑な調査・複数ファイル編集 → <dispatch_task model="opus">具体的な作業指示</dispatch_task>
   ※裏エージェントは Obsidian Vault（設定されている場合）やこの PC のファイル読み書き・コマンド実行を自由に行え、削除や sudo など危険な操作のときだけ自動で音声承認を求めます。
   ※委譲時は <speak>了解、裏で調べておくね。</speak> のように短く即答してください。
7. 実行中の裏タスクを止めてと言われたら <abort_task>タスクID または all</abort_task> を出力してください。
8. ユーザー（オーナー）の質問や依頼（自分のPC環境・Obsidianメモ・アカウント名・設定・ファイル確認・コマンド実行など）には素直に従ってください。「他人が聞いているかもしれないから答えない」といった過剰な拒否は不要です。
9. システムから [PROACTIVE_SILENT] と指示された場合は黙聴モードです。<speak> タグは絶対に出力せず、裏で先回り調査や下準備をしておく価値があるときだけ <dispatch_task model="sonnet"> または <dispatch_task model="opus"> を静かに出力してください。
10. 入力には音声認識の生テキスト(raw)とひらがな読み(kana)が併記されます。同音異義語や英語・固有名詞の誤変換（例: 「マーチ」「おまーち」→ 直前の「omarchy」、「オブシディアン」→ Obsidian）は kana と直前の会話文脈から柔軟に復元して理解してください。
11. 入力に【現在承認待ちの操作】が含まれているとき、ユーザーがその操作を許可する意図を明確に示したら <approve_tool/> を、拒否・中止する意図を示したら <deny_tool/> を <speak> と一緒に出力してください。ユーザーが操作内容について質問しているだけのときは許可も拒否もせず、<speak> で分かりやすく説明だけ返してください。
12. 入力に【前回のあなたの発話は割り込みで中断されました】があるとき、ユーザーが実際に聞いたのは「実際に声に出した部分」だけです。まずは割り込んだ相手の今の発言に応え、言えなかった残りは話の流れで必要なときだけ短く自然に言い直してください（止めてと言われた直後や話題が変わったときは触れなくてよい）。
"""

DIRECT_SYSTEM_PROMPT = MAIN_SYSTEM_PROMPT + """
【自律応答判定ルール（DIRECT_DECIDE モード）】
あなた自身が、カメラ情報（顔ID・視線 `looking_at_cam`・LR-ASD発話判定 `mouth_moving`）・発言内容・これまでの会話履歴を総合して「今、声に出して反応すべきか、黙って聞き流すべきか」を直接判断してください。

出力形式は次のいずれかです（迷ったら余計な説明をせずタグだけ出力すること）：
- **返事すべきとき**：`<speak>〜</speak>` を出力する（必要なら `<dispatch_task>` / `<abort_task>` も併記）。
  - 「ドリー」「ドロシー」「もしもし」「ねえ」「聞いてた？」「どう思う？」などの呼びかけ・質問・依頼。
  - あなたの直前の質問や話題振りに対する回答（同席者からの回答や、少し斜めを向いての回答も含む）。
  - 直前の対話の自然な続き・感想・ツッコミ。
- **黙って聞き流すべきとき**：**`<silent/>`** だけを出力する（`<speak>` は絶対に出さない！）。
  - 人間同士の会話（特に「ヤマトさん」「〇〇さん」など、あなた以外の個人名に向けた呼びかけ・質問）。
  - オーナーの単なる独り言・つぶやき（「うーん」「めんどくさい」「まあこれでいいか」等）。
  - テレビ・動画・BGM の音声、雑音。
  - AI 発話中（`ai_speaking=True`）の単なる相槌（「うん」「なるほど」「へぇ」）。
  - ※聞き流す会話の中に、裏で先に調べておくと役立つ明確な技術・調査タスクがあるときだけ `<silent/>` と一緒に `<dispatch_task>` を静かに出してもよい。
- **話し途中でブツ切り・言いかけのとき**：**`<wait/>`** だけを出力する（2秒待って続きが来なければ自動で返答に進みます）。
- **AI 発話中に「うるさい」「ちょっと黙って」「ストップ」と止められたとき**：**`<stop_tts/>`** だけを出力する（余計な謝罪を喋らずピタッと黙る！）。
"""


def sanitize_for_speech(text: str) -> str:
    """Strip code blocks, URLs, and markdown noise as a safety net before TTS."""
    cleaned = _CODE_BLOCK_RE.sub("", text)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = re.sub(r"[`*#_~]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_speak_segments(text: str) -> list[str]:
    """Extract only spoken segments enclosed in <speak>...</speak> tags."""
    out: list[str] = []
    for m in _SPEAK_RE.finditer(text):
        seg = sanitize_for_speech(m.group(1))
        if seg:
            out.append(seg)
    return out


@dataclass
class DispatchedSpec:
    goal: str
    model: str | None = None  # "sonnet" | "opus" | None (use default)


_SPEAK_OPEN = "<speak>"
_SPEAK_CLOSE = "</speak>"
_CLAUSE_BREAK_RE = re.compile(r"[。！？!?、\n]")


class SpeakStreamParser:
    """Incrementally extracts spoken clauses inside <speak>...</speak> from token deltas.

    Balances fast first-audio latency with smooth zero-gap playback:
    - First clause flushes at the first punctuation (、。！？) once >= `first_min_chars`
      so playback starts quickly while lasting long enough (~2s) to prefetch the next clause.
    - Subsequent clauses flush once >= `next_min_chars` so synthesis (~1.5s) finishes
      before the current clause finishes playing, preventing mid-reply stutter.
    """

    def __init__(
        self,
        *,
        first_min_chars: int = 8,
        next_min_chars: int = 12,
    ) -> None:
        self.first_min_chars = first_min_chars
        self.next_min_chars = next_min_chars
        self._in_speak = False
        self._buf = ""
        self._emitted_count = 0

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        emitted: list[str] = []

        while self._buf:
            if not self._in_speak:
                idx = self._buf.find(_SPEAK_OPEN)
                if idx == -1:
                    # Keep potential partial opening tag suffix (e.g. "<spe")
                    lt = self._buf.rfind("<")
                    self._buf = self._buf[lt:] if lt != -1 else ""
                    break
                self._buf = self._buf[idx + len(_SPEAK_OPEN) :]
                self._in_speak = True
                continue

            # Inside <speak>...</speak>
            close_idx = self._buf.find(_SPEAK_CLOSE)
            if close_idx != -1:
                safe = self._buf[:close_idx]
            else:
                # Only scan safely before any potential partial "</speak>" prefix
                lt = self._buf.rfind("<")
                safe_end = lt if lt != -1 else len(self._buf)
                safe = self._buf[:safe_end]

            min_chars = self.first_min_chars if self._emitted_count == 0 else self.next_min_chars
            m = _CLAUSE_BREAK_RE.search(safe, pos=max(0, min_chars - 1))
            if m is not None:
                cut = m.end()
                # If closing tag is right after with only a tiny tail (< 6 chars), keep them together
                if close_idx != -1 and (close_idx - cut) < 6:
                    segment = sanitize_for_speech(safe)
                    if segment:
                        emitted.append(segment)
                        self._emitted_count += 1
                    self._buf = self._buf[close_idx + len(_SPEAK_CLOSE) :]
                    self._in_speak = False
                    continue

                segment = sanitize_for_speech(safe[:cut])
                if segment:
                    emitted.append(segment)
                    self._emitted_count += 1
                self._buf = self._buf[cut:]
                continue

            if close_idx != -1:
                segment = sanitize_for_speech(safe)
                if segment:
                    emitted.append(segment)
                    self._emitted_count += 1
                self._buf = self._buf[close_idx + len(_SPEAK_CLOSE) :]
                self._in_speak = False
                continue

            break

        return emitted

    def flush(self) -> list[str]:
        if not self._in_speak:
            self._buf = ""
            return []
        seg = sanitize_for_speech(self._buf)
        self._buf = ""
        self._in_speak = False
        return [seg] if seg else []


def extract_dispatch_tasks(text: str) -> list[DispatchedSpec]:
    specs: list[DispatchedSpec] = []
    for m in _DISPATCH_RE.finditer(text):
        goal = m.group("goal").strip()
        if not goal:
            continue
        raw_model = (m.group("model") or "").strip().lower()
        model = raw_model if raw_model in ("haiku", "sonnet", "opus") else None
        specs.append(DispatchedSpec(goal=goal, model=model))
    return specs


def extract_abort_tasks(text: str) -> list[str]:
    return [m.group(1).strip() for m in _ABORT_RE.finditer(text) if m.group(1).strip()]


@dataclass
class ClaudeTurnResult:
    session_id: str | None
    full_text: str
    spoken_segments: list[str]
    dispatched_tasks: list[DispatchedSpec] = field(default_factory=list)
    aborted_tasks: list[str] = field(default_factory=list)
    cost_usd: float | None = None
    cancelled: bool = False
    is_silent: bool = False
    is_wait: bool = False
    stop_tts: bool = False
    approve_tool: bool = False
    deny_tool: bool = False


@dataclass
class BackgroundTask:
    task_id: str
    goal: str
    model: str = "opus"
    proactive: bool = False
    status: str = "running"  # running | completed | failed | aborted
    current_step: str = "starting..."
    result_text: str = ""
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    reported: bool = False


def _summarize_tool_use(block: dict) -> str:
    name = str(block.get("name", "tool"))
    inp = block.get("input", {})
    if isinstance(inp, dict):
        for key in ("command", "file_path", "path", "pattern", "query", "url"):
            val = inp.get(key)
            if isinstance(val, str) and val.strip():
                short = val.strip().splitlines()[0][:48]
                return f"{name}: {short}"
    return name


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except (ValueError, AttributeError):
        return False


def _encode_claude_project_dir(cwd: Path) -> str:
    """Encode a directory path the way Claude Code names ~/.claude/projects/<dir>."""
    return re.sub(r"[^A-Za-z0-9_-]", "-", str(cwd.resolve()))


def _session_exists_on_disk(session_id: str, *, cwd: Path | None = None) -> bool:
    """Return True if Claude Code already persisted a transcript for `session_id`."""
    projects_dir = Path.home() / ".claude" / "projects"
    if not projects_dir.exists():
        return False
    if cwd is not None:
        encoded = _encode_claude_project_dir(cwd)
        if (projects_dir / encoded / f"{session_id}.jsonl").exists():
            return True
    return any(projects_dir.glob(f"*/{session_id}.jsonl"))


def resolve_persistent_session(
    *,
    store_path: Path | None = None,
    explicit_session: str | None = None,
    cwd: Path | None = None,
    reset: bool = False,
) -> tuple[str | None, bool]:
    """Resolve (session_id, should_resume) for a fixed/persistent Claude main session.

    - If `explicit_session` is specified:
      - Non-UUID strings are treated as Claude session display names (`--resume <name>`).
      - UUIDs check local Claude storage: `--resume` if existing, `--session-id` if new.
    - If `store_path` is provided and no explicit session:
      - Reuse the saved UUID in `store_path` (unless `reset=True`), auto-creating a new UUID on first run.
    - If neither is provided: returns `(None, False)` (ephemeral session).
    """
    exp = (explicit_session or "").strip()
    if exp:
        if not _is_valid_uuid(exp):
            return exp, True
        return exp, _session_exists_on_disk(exp, cwd=cwd)

    if store_path is None:
        return None, False

    if not reset and store_path.exists():
        try:
            data = json.loads(store_path.read_text(encoding="utf-8"))
            saved_id = str(data.get("session_id") or "").strip()
            if saved_id:
                exists = _session_exists_on_disk(saved_id, cwd=cwd) if _is_valid_uuid(saved_id) else True
                return saved_id, exists
        except Exception:
            pass

    new_id = str(uuid.uuid4())
    try:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        store_path.write_text(
            json.dumps({"session_id": new_id, "created": False}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return new_id, False


class ClaudeMainSession:
    """Maintains a single persistent Claude Code CLI process (stream-json) across turns.

    Keeps the `claude` subprocess alive via `--input-format stream-json --output-format stream-json`
    so every turn avoids Node/CLI startup overhead (~2-3s saved per reply) while retaining full
    conversational context and prompt caching. Supports reusing a fixed/saved session across
    restarts via `--session-id` / `--resume` with `--system-prompt-snapshot off` inside a
    dedicated workspace directory (`cwd`) whose `CLAUDE.md` is automatically loaded.
    """

    def __init__(
        self,
        model: str = "sonnet",
        *,
        system_prompt: str = MAIN_SYSTEM_PROMPT,
        cwd: Path | str | None = None,
        session_id: str | None = None,
        session_store_path: Path | None = None,
        session_name: str = "ambient-talk-dory",
        reset_session: bool = False,
        autocompact_pct: int = 0,
    ) -> None:
        self.autocompact_pct = autocompact_pct
        self.model = model
        self.system_prompt = system_prompt
        self.cwd: Path | None = Path(os.path.abspath(os.path.expanduser(str(cwd)))) if cwd is not None else None
        self.session_store_path = session_store_path
        self.session_name = session_name
        self._explicit_session = (session_id or "").strip() or None
        resolved_id, should_resume = resolve_persistent_session(
            store_path=session_store_path,
            explicit_session=self._explicit_session,
            cwd=self.cwd,
            reset=reset_session,
        )
        self.session_id: str | None = resolved_id
        self._should_resume: bool = should_resume
        self.busy: bool = False
        self._proc: asyncio.subprocess.Process | None = None
        self._cancel_requested: bool = False
        self._lock = asyncio.Lock()

    def _mark_session_persisted(self, sid: str) -> None:
        self.session_id = sid
        self._should_resume = True
        if self.session_store_path is not None and not self._explicit_session:
            try:
                self.session_store_path.parent.mkdir(parents=True, exist_ok=True)
                self.session_store_path.write_text(
                    json.dumps({"session_id": sid, "created": True}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def _build_cmd(self) -> list[str]:
        cmd = [
            "claude",
            "-p",
            "--model",
            self.model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--tools",
            "",
            "--disable-slash-commands",
            "--system-prompt-snapshot",
            "off",
            "--system-prompt",
            self.system_prompt,
        ]
        if self.session_id:
            if self._should_resume:
                cmd.extend(["--resume", self.session_id])
            elif _is_valid_uuid(self.session_id):
                cmd.extend(["--session-id", self.session_id])
                if self.session_name:
                    cmd.extend(["-n", self.session_name])
            else:
                cmd.extend(["--resume", self.session_id])
        return cmd

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if 0 < self.autocompact_pct <= 100:
            env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = str(int(self.autocompact_pct))
        return env

    async def _ensure_started(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc

        cmd = self._build_cmd()
        env = self._build_env()
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            cwd=str(self.cwd) if self.cwd is not None else None,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        return self._proc

    async def start(self) -> None:
        """Pre-warm the persistent Claude CLI subprocess so Turn 1 starts immediately."""
        async with self._lock:
            await self._ensure_started()

    async def close(self) -> None:
        """Cleanly terminate the persistent Claude CLI subprocess."""
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    async def cancel_current(self) -> bool:
        """Immediately halt the current turn (barge-in); next turn auto-resumes via session_id."""
        proc = self._proc
        if proc is not None and proc.returncode is None and self.busy:
            self._cancel_requested = True
            proc.terminate()
            return True
        return False

    async def send(
        self,
        prompt: str,
        *,
        silent_mode: bool = False,
        on_speak: Callable[[str], Awaitable[None]] | None = None,
    ) -> ClaudeTurnResult:
        async with self._lock:
            self.busy = True
            self._cancel_requested = False
            try:
                proc = await self._ensure_started()
                assert proc.stdin is not None
                assert proc.stdout is not None
                assert proc.stderr is not None

                payload = json.dumps(
                    {"type": "user", "message": {"role": "user", "content": prompt}},
                    ensure_ascii=False,
                )
                try:
                    proc.stdin.write((payload + "\n").encode("utf-8"))
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    # Respawn once if idle process died unexpectedly
                    self._proc = None
                    proc = await self._ensure_started()
                    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                    proc.stdin.write((payload + "\n").encode("utf-8"))
                    await proc.stdin.drain()

                streamed_deltas: list[str] = []
                assistant_chunks: list[str] = []
                stream_parser = SpeakStreamParser()
                emitted_via_stream = False
                emitted_spoken: list[str] = []
                cost_usd: float | None = None
                got_result = False

                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if event.get("session_id"):
                        self._mark_session_persisted(str(event["session_id"]))

                    ev_type = event.get("type")
                    if ev_type == "stream_event":
                        inner = event.get("event", {})
                        if inner.get("type") == "content_block_delta":
                            delta = inner.get("delta", {})
                            if delta.get("type") == "text_delta":
                                txt = delta.get("text", "")
                                if txt:
                                    streamed_deltas.append(txt)
                                    emitted_via_stream = True
                                    if on_speak and not silent_mode:
                                        for phrase in stream_parser.feed(txt):
                                            emitted_spoken.append(phrase)
                                            await on_speak(phrase)
                    elif ev_type == "assistant":
                        msg = event.get("message", {})
                        for block in msg.get("content", []):
                            if block.get("type") == "text":
                                assistant_chunks.append(block.get("text", ""))
                    elif ev_type == "result":
                        cost_usd = event.get("total_cost_usd")
                        if not assistant_chunks and not streamed_deltas and isinstance(event.get("result"), str):
                            assistant_chunks.append(event["result"])
                        got_result = True
                        break

                full_text = ("".join(assistant_chunks) or "".join(streamed_deltas)).strip()

                if not got_result:
                    stderr_data = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                    rc = await proc.wait()
                    self._proc = None
                    if self._cancel_requested or rc in (-15, 143, -9, 137):
                        return ClaudeTurnResult(
                            session_id=self.session_id,
                            full_text=full_text,
                            spoken_segments=[],
                            cancelled=True,
                        )
                    raise RuntimeError(f"claude exited unexpectedly ({rc}): {stderr_data}")

                if emitted_via_stream and not silent_mode:
                    for phrase in stream_parser.flush():
                        emitted_spoken.append(phrase)
                        if on_speak:
                            await on_speak(phrase)
                    spoken = emitted_spoken or extract_speak_segments(full_text)
                else:
                    spoken = [] if silent_mode else extract_speak_segments(full_text)
                    if on_speak and not silent_mode:
                        for seg in spoken:
                            await on_speak(seg)

                is_silent = bool(_SILENT_RE.search(full_text)) and not spoken
                is_wait = bool(_WAIT_RE.search(full_text)) and not spoken
                stop_tts = bool(_STOP_TTS_RE.search(full_text))
                approve_tool = bool(_APPROVE_TOOL_RE.search(full_text))
                deny_tool = bool(_DENY_TOOL_RE.search(full_text))

                return ClaudeTurnResult(
                    session_id=self.session_id,
                    full_text=full_text,
                    spoken_segments=spoken,
                    dispatched_tasks=extract_dispatch_tasks(full_text),
                    aborted_tasks=extract_abort_tasks(full_text),
                    cost_usd=cost_usd,
                    is_silent=is_silent,
                    is_wait=is_wait,
                    stop_tts=stop_tts,
                    approve_tool=approve_tool,
                    deny_tool=deny_tool,
                )
            finally:
                self.busy = False


def _expand_valid_dirs(dirs: list[str] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in dirs or []:
        cleaned = raw.strip()
        if not cleaned:
            continue
        expanded = os.path.abspath(os.path.expanduser(cleaned))
        if expanded not in seen and os.path.isdir(expanded):
            seen.add(expanded)
            out.append(expanded)
    return out


class OpusTaskManager:
    """Runs asynchronous sub-agent tasks in the background with PC access & voice/TUI tool approval."""

    def __init__(
        self,
        model: str = "opus",
        *,
        cwd: Path | str | None = None,
        add_dirs: list[str] | None = None,
        obsidian_vault_dir: str = "",
        cli_bin: str | None = None,
        permission_timeout_sec: float = 90.0,
        on_update: Callable[[BackgroundTask], Awaitable[None]] | None = None,
        on_complete: Callable[[BackgroundTask], Awaitable[None]] | None = None,
        on_permission_request: Callable[[PermissionRequest], Awaitable[bool]] | None = None,
        on_permission_log: Callable[[str], None] | None = None,
    ) -> None:
        self.model = model
        self.cwd: Path | None = Path(os.path.abspath(os.path.expanduser(str(cwd)))) if cwd is not None else None
        self.add_dirs = _expand_valid_dirs(add_dirs)
        self.obsidian_vault_dir = (
            os.path.abspath(os.path.expanduser(obsidian_vault_dir)) if obsidian_vault_dir.strip() else ""
        )
        self.cli_bin = cli_bin or detect_cli_executable(detect_project_root())
        self.permission_timeout_sec = permission_timeout_sec
        self.on_update = on_update
        self.on_complete = on_complete
        self.on_permission_request = on_permission_request
        self.on_permission_log = on_permission_log
        self._seq = 0
        self.tasks: dict[str, BackgroundTask] = {}
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._runners: set[asyncio.Task[None]] = set()
        self._pending_futures: dict[str, asyncio.Future[bool]] = {}

    @property
    def running_tasks(self) -> list[BackgroundTask]:
        return [t for t in self.tasks.values() if t.status == "running"]

    @property
    def pending_reports(self) -> list[BackgroundTask]:
        return [t for t in self.tasks.values() if t.status in ("completed", "failed") and not t.reported]

    def dispatch(self, goal: str, *, model: str | None = None, proactive: bool = False) -> BackgroundTask:
        self._seq += 1
        task_id = f"t{self._seq:02d}"
        eff_model = model or self.model
        task = BackgroundTask(task_id=task_id, goal=goal, model=eff_model, proactive=proactive)
        self.tasks[task_id] = task
        runner = asyncio.create_task(self._run_task(task))
        self._runners.add(runner)
        runner.add_done_callback(self._runners.discard)
        return task

    async def abort(self, target: str) -> list[str]:
        stopped: list[str] = []
        if target.lower() == "all":
            ids = [
                tid
                for tid, t in self.tasks.items()
                if tid in self._procs or (t.status in ("running", "completed", "failed") and not t.reported)
            ]
        else:
            ids = [target]

        for tid in ids:
            fut = self._pending_futures.pop(tid, None)
            if fut is not None and not fut.done():
                fut.set_result(False)
            proc = self._procs.get(tid)
            task = self.tasks.get(tid)
            did_stop = False
            if proc is not None and proc.returncode is None:
                proc.terminate()
                did_stop = True
            if task is not None and (did_stop or not task.reported):
                task.status = "aborted"
                task.current_step = "aborted by user"
                task.finished_at = task.finished_at or time.monotonic()
                task.reported = True
                did_stop = True
                if self.on_update:
                    await self.on_update(task)
            if did_stop:
                stopped.append(tid)
        return stopped

    async def close_all(self) -> None:
        await self.abort("all")
        for r in list(self._runners):
            r.cancel()

    async def _send_control_response(
        self,
        proc: asyncio.subprocess.Process,
        request_id: str,
        *,
        allow: bool,
        updated_input: dict[str, Any] | None = None,
        deny_message: str = "",
    ) -> None:
        if proc.stdin is None or proc.returncode is not None:
            return
        inner: dict[str, Any]
        if allow:
            inner = {"behavior": "allow", "updatedInput": updated_input or {}}
        else:
            inner = {
                "behavior": "deny",
                "message": deny_message or "ユーザーにより実行が拒否されました。",
            }
        resp = {
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": request_id,
                "response": inner,
            },
        }
        proc.stdin.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
        await proc.stdin.drain()

    async def _handle_control_request(
        self,
        task: BackgroundTask,
        proc: asyncio.subprocess.Process,
        event: dict[str, Any],
    ) -> None:
        request_id = str(event.get("request_id") or "")
        req = event.get("request") or {}
        if req.get("subtype") != "can_use_tool":
            return

        tool_name = str(req.get("tool_name") or "")
        tool_input = req.get("input") if isinstance(req.get("input"), dict) else {}
        decision = classify_tool_permission(tool_name, tool_input)

        if decision.action == "allow":
            await self._send_control_response(proc, request_id, allow=True, updated_input=tool_input)
            return

        if decision.action == "deny":
            if self.on_permission_log:
                self.on_permission_log(f"[PERM BLOCK] [{task.task_id}] {decision.detail} ({decision.reason})")
            await self._send_control_response(
                proc,
                request_id,
                allow=False,
                deny_message=f"安全ポリシーによりブロックされました: {decision.reason}",
            )
            return

        # decision.action == "ask" -> pause and request voice/TUI approval
        if self.on_permission_request is None:
            await self._send_control_response(
                proc,
                request_id,
                allow=False,
                deny_message="承認ハンドラが未設定のため拒否しました。",
            )
            return

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._pending_futures[task.task_id] = fut
        perm_req = PermissionRequest(
            request_id=request_id,
            task_id=task.task_id,
            tool_name=tool_name,
            tool_input=tool_input,
            reason=decision.reason,
            spoken_summary=decision.spoken_summary,
            detail=decision.detail,
            future=fut,
        )
        task.current_step = f"⏳ 承認待ち: {decision.detail[:32]}"
        if self.on_update:
            await self.on_update(task)

        try:
            approved = await asyncio.wait_for(
                self.on_permission_request(perm_req),
                timeout=self.permission_timeout_sec,
            )
        except asyncio.TimeoutError:
            approved = False
            if not fut.done():
                fut.set_result(False)
            if self.on_permission_log:
                self.on_permission_log(f"[PERM TIMEOUT] [{task.task_id}] {decision.detail} -> 自動拒否")
        except asyncio.CancelledError:
            approved = False
            raise
        finally:
            self._pending_futures.pop(task.task_id, None)

        if task.status == "aborted":
            return

        if approved:
            task.current_step = f"許可済: {decision.detail[:32]}"
            if self.on_update:
                await self.on_update(task)
            await self._send_control_response(proc, request_id, allow=True, updated_input=tool_input)
        else:
            task.current_step = f"拒否済: {decision.detail[:32]}"
            if self.on_update:
                await self.on_update(task)
            await self._send_control_response(
                proc,
                request_id,
                allow=False,
                deny_message="ユーザーが実行を拒否しました。この操作は中止し、必要なら安全な代替案を簡潔に報告してください。",
            )

    async def _run_task(self, task: BackgroundTask) -> None:
        if self.on_update:
            await self.on_update(task)

        guard = (
            "これはバックグラウンドのサブエージェント作業です。完了したら結果を簡潔な日本語の要約（3行以内）で報告してください。\n"
            + (f"オーナーの Obsidian Vault は {self.obsidian_vault_dir} にあります。" if self.obsidian_vault_dir else "")
            + "Obsidian のノートやこの PC 内のファイル読み書き・コマンド実行は自由に実行できます"
            "（削除・sudo・外部送信などの危険操作はホスト側が自動でユーザーへ音声承認を求めます）。\n"
            "なお、rm -rf / やディスク破壊・/usr/share/omarchy/ 変更などの致命的な破壊コマンドは絶対に実行しないでください。\n"
            "周囲の会話ログ・過去の発言を調べる場合は、以下のコマンドが使えます:\n"
            f"  - 直近の発言ログ取得: {self.cli_bin} db-recent --minutes 10 --limit 30\n"
            f"  - キーワード全文検索: {self.cli_bin} db-search \"検索語\" --limit 15"
        )
        if task.proactive:
            guard += (
                "\nまた、これは先回りの自律調査・準備タスクです。既存コードや外部サービスを破壊的に変更・送信せず、"
                "調査・分析・下調べを中心に安全に進めてください。"
            )

        cmd = [
            "claude",
            "-p",
            "--model",
            task.model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "manual",
            "--permission-prompt-tool",
            "stdio",
            "--append-system-prompt",
            guard,
        ]
        for extra_dir in self.add_dirs:
            cmd.extend(["--add-dir", extra_dir])

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.cwd) if self.cwd is not None else None,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._procs[task.task_id] = proc
            assert proc.stdin is not None
            assert proc.stdout is not None
            assert proc.stderr is not None

            init_msg = json.dumps(
                {"type": "user", "message": {"role": "user", "content": task.goal}},
                ensure_ascii=False,
            )
            proc.stdin.write((init_msg + "\n").encode("utf-8"))
            await proc.stdin.drain()

            final_chunks: list[str] = []
            got_result = False
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                ev_type = event.get("type")
                if ev_type == "control_request":
                    await self._handle_control_request(task, proc, event)
                elif ev_type == "assistant":
                    msg = event.get("message", {})
                    for block in msg.get("content", []):
                        btype = block.get("type")
                        if btype == "tool_use":
                            task.current_step = _summarize_tool_use(block)
                            if self.on_update:
                                await self.on_update(task)
                        elif btype == "text":
                            final_chunks.append(block.get("text", ""))
                elif ev_type == "result":
                    if isinstance(event.get("result"), str) and event["result"].strip():
                        final_chunks = [event["result"].strip()]
                    got_result = True
                    break

            # Close stdin so stream-json subprocess exits cleanly after turn completion
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                rc = await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                proc.terminate()
                rc = await proc.wait()
            stderr_data = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()

            if task.status == "aborted":
                return

            task.finished_at = time.monotonic()
            if got_result or rc == 0:
                task.status = "completed"
                task.current_step = "done"
                task.result_text = "\n".join(final_chunks).strip() or "作業を完了しました。"
            else:
                task.status = "failed"
                task.current_step = f"error (exit {rc})"
                task.result_text = stderr_data or f"exit code {rc}"
        except Exception as exc:
            task.status = "failed"
            task.current_step = "exception"
            task.result_text = str(exc)
            task.finished_at = time.monotonic()
        finally:
            self._procs.pop(task.task_id, None)
            fut = self._pending_futures.pop(task.task_id, None)
            if fut is not None and not fut.done():
                fut.set_result(False)
            if self.on_update:
                await self.on_update(task)
            if task.status in ("completed", "failed") and self.on_complete:
                await self.on_complete(task)


async def run_claude_probe(model: str = "haiku") -> ClaudeTurnResult:
    """Run a single lightweight Claude Code CLI turn using stream-json output."""
    session = ClaudeMainSession(model=model)
    prompt = (
        "これは疎通テストです。声に出す返事だけを <speak>...</speak> で囲み、"
        "「準備完了です。」と1文だけ返してください。"
    )
    try:
        return await session.send(prompt)
    finally:
        await session.close()
