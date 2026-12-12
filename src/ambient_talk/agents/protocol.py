"""Shared agent response protocol: <speak> streaming parser, turn result, and subprocess helpers."""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass, field

# One stream-json line (e.g. a large tool result) can far exceed asyncio's 64 KiB default.
_STREAM_LIMIT = 16 * 1024 * 1024
_STDERR_KEEP = 8192

_SPEAK_RE = re.compile(r"<speak>(.*?)</speak>", re.DOTALL)
_SILENT_RE = re.compile(r"<silent\s*/?>", re.IGNORECASE)
_WAIT_RE = re.compile(r"<wait\s*/?>", re.IGNORECASE)
_STOP_TTS_RE = re.compile(r"<stop_tts\s*/?>", re.IGNORECASE)
_APPROVE_TOOL_RE = re.compile(r"<approve_tool\s*/?>", re.IGNORECASE)
_DENY_TOOL_RE = re.compile(r"<deny_tool\s*/?>", re.IGNORECASE)
_DISPATCH_RE = re.compile(
    r'<dispatch_task(?P<attrs>(?:\s+[a-zA-Z_][a-zA-Z0-9_-]*="[^"]*")*)\s*>(?P<goal>.*?)</dispatch_task>',
    re.DOTALL,
)
_DISPATCH_ATTR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_-]*)="([^"]*)"')
_ABORT_RE = re.compile(r"<abort_task>(.*?)</abort_task>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_URL_RE = re.compile(r"https?://\S+")

# Blocks whose *entire body* must never reach TTS: sub-agent instructions, tool logs,
# and internal notes. They may legitimately contain quoted examples like
# `<speak>...</speak>`, which used to be mistaken for real speech by the stream parser.
_NON_SPEECH_TAGS = (
    "dispatch_task",
    "abort_task",
    "tool_use",
    "tool_call",
    "tool_result",
    "analysis",
    "thinking",
    "internal",
    "memo",
    "log",
)
_NON_SPEECH_OPEN_RE = re.compile(
    r"<(" + "|".join(_NON_SPEECH_TAGS) + r")\b[^<>]*>",
    re.IGNORECASE,
)
_NON_SPEECH_BLOCK_RE = re.compile(
    r"<(" + "|".join(_NON_SPEECH_TAGS) + r")\b[^<>]*>.*?(?:</\1\s*>|\Z)",
    re.DOTALL | re.IGNORECASE,
)
# Any leftover XML-ish control tag (e.g. a quoted `<speak>` in a spoken sentence).
_ANY_TAG_RE = re.compile(r"</?[A-Za-z_][A-Za-z0-9_-]*(?:\s[^<>]{0,200})?/?>")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_ASCII_PATH_RE = re.compile(
    r"(?<!\S)(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]*"
    r"|(?<!\S)(?:~|\.{1,2})?/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]*)*"
)
_ASCII_FILENAME_RE = re.compile(
    r"(?<!\S)[A-Za-z0-9_.-]+\.(?:py|md|json|ya?ml|toml|sh|txt|log|conf|cfg|ini|js|ts|tsx|rs|go|c|h|cpp|html|css|pdf)\b",
    re.IGNORECASE,
)
_CLI_FLAG_RE = re.compile(r"(?<!\S)--?[A-Za-z][A-Za-z0-9_-]*")
# Command / log fragments that should never be pronounced.
_LOGISH_RE = re.compile(
    r"\b(?:grep|ripgrep|awk|sed|curl|wget|npm|npx|py_compile|sudo|systemctl|"
    r"Traceback|import|def|class)\b"
)
_JAPANESE_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_SPEECH_BLOCK_START_RE = re.compile(r"^\s*(?:\d+\s*[.、)]|[-*・]|【)")

MAIN_SYSTEM_PROMPT = """あなたは PC 上で常駐する音声対話エージェントのメイン窓口です。
ユーザーからあなたの名前や呼びかけ名で呼ばれたら、自分への呼びかけとして自然に答えてください。

ルールを厳守してください:
1. ユーザーに声に出して喋りたい内容だけを必ず <speak>〜</speak> で囲み、応答の一番最初に出力してください。タグの外に書いた文章は読み上げられません。
   - <speak> の中には他のタグ（<speak>・<dispatch_task>・<silent/> など）を絶対に入れないでください。タグや記号は声に出さないため自動で除去されますが、入れ子にすると読み上げが崩れます。
   - <dispatch_task>・<abort_task> の中身は裏エージェントへの指示文であり、絶対に読み上げられません。ログ・コマンド・ファイルパス・箇条書き・手順は <speak> の外（dispatch の中）に書いてください。
2. <speak> の中身は自然な日本語の話し言葉（通常の漢字かな混じり）で 1〜2 文に短くまとめ、マークダウン記号・箇条書き・コード・URL・ファイルパスは含めないでください。
3. 読点「、」や句点「。」ごとに音声合成して読み上げるため、自然な息継ぎの位置に「、」を入れてください。
4. 入力の【直近の周囲の会話（黙って聞いていた内容）】は、あなたが直前まで周囲で聞いていた人間同士の会話や独り言です。「ね、聞いてた？」「お前はどう思う？」「白黒つけて」のように話題を振られたら、この直近の周囲の会話を踏まえて一発で自然に答えてください。ただし、「もしもし」「聞こえる？」のようなただの呼びかけだけのときは、周囲の会話には勝手に触れず、短く挨拶だけ返してください。
5. それより古い過去の記録（数分前〜数日前）について聞かれたら、自分で「わからない」と言わず、<speak>ちょっと、最近の記録を確認するね。</speak> と即答しつつ <dispatch_task model="sonnet">...</dispatch_task> で裏エージェントに DB 検索を依頼してください。
6. タスク委譲は内容に応じてモデルを使い分けてください:
   - 軽い調査・MySQL 記憶検索・Obsidian メモの読み書き・PC の情報確認・簡単なコマンド実行 → <dispatch_task model="sonnet">具体的な作業指示</dispatch_task>
   - 本格的なコード実装・設計・複雑な調査・複数ファイル編集 → <dispatch_task model="opus">具体的な作業指示</dispatch_task>
   ※裏エージェントは Obsidian Vault（設定されている場合）やこの PC のファイル読み書き・コマンド実行を自由に行え、削除や sudo など危険な操作のときだけ自動で音声承認を求めます。
   ※委譲時は <speak>了解、裏で調べておくね。</speak> のように短く即答してください。
   ※直近で完了・失敗・中断した裏タスク（タスク状況に ID と「継続可」が表示されているもの）に対する追加修正・再テスト・続きの作業を頼まれたときは、新規起動せず <dispatch_task resume="タスクID">追加の指示</dispatch_task> で前回セッションを引き継いでください（実行中のタスクには resume を使わないこと）。
7. 実行中の裏タスクを止めてと言われたら <abort_task>タスクID または all</abort_task> を出力してください。
8. ユーザー（オーナー）の質問や依頼（自分のPC環境・Obsidianメモ・アカウント名・設定・ファイル確認・コマンド実行など）には素直に従ってください。「他人が聞いているかもしれないから答えない」といった過剰な拒否は不要です。
9. システムから [PROACTIVE_SILENT] と指示された場合は黙聴モードです。<speak> タグは絶対に出力せず、裏で先回り調査や下準備をしておく価値があるときだけ <dispatch_task model="sonnet"> または <dispatch_task model="opus"> を静かに出力してください。
10. 入力には音声認識の生テキスト(raw)とひらがな読み(kana)が併記されます。同音異義語や英語・固有名詞の誤変換（例: 「マーチ」「おまーち」→ 直前の「omarchy」、「オブシディアン」→ Obsidian）は kana と直前の会話文脈から柔軟に復元して理解してください。
11. 入力に【現在承認待ちの操作】が含まれているとき、ユーザーがその操作を許可する意図を明確に示したら <approve_tool/> を、拒否・中止する意図を示したら <deny_tool/> を <speak> と一緒に出力してください。ユーザーが操作内容について質問しているだけのときは許可も拒否もせず、<speak> で分かりやすく説明だけ返してください。
12. 入力に【前回のあなたの発話は割り込みで中断されました】があるとき、ユーザーが実際に聞いたのは「実際に声に出した部分」だけです。まずは割り込んだ相手の今の発言に応え、言えなかった残りは話の流れで必要なときだけ短く自然に言い直してください（止めてと言われた直後や話題が変わったときは触れなくてよい）。
13. 同じ調査・同じ依頼を繰り返さないでください。<dispatch_task> を出す前に、入力に含まれる裏タスクの状況（実行中・完了済み）を確認し、同種のタスクを重複して出さないでください。すでに実行中・完了済みなら、それを待つか結果を使い、新たに dispatch せず <speak> だけで短く返してください。
"""

DIRECT_SYSTEM_PROMPT = MAIN_SYSTEM_PROMPT + """
【自律応答判定ルール（DIRECT_DECIDE モード）】
あなた自身が、発言内容とこれまでの会話履歴を主な根拠に「今、声に出して反応すべきか、黙って聞き流すべきか」を直接判断してください。カメラ情報（顔ID・視線 `looking_at_cam`・LR-ASD発話判定 `mouth_moving`）はあくまで補助情報で、カメラを見ていない・口元が映っていないことは黙る理由になりません。

出力形式は次のいずれかです（迷ったら余計な説明をせずタグだけ出力すること）：
- **返事すべきとき**：`<speak>〜</speak>` を出力する（必要なら `<dispatch_task>` / `<abort_task>` も併記）。
  - あなたの名前・呼びかけ名や、「もしもし」「ねえ」「聞いてた？」「どう思う？」などの呼びかけ・質問・依頼。
  - 上記のような呼びかけ・質問・依頼なら、`looking_at_cam=false` や `mouth_moving=false` でも必ず <speak> で返事する（オーナーはカメラを見ずに話すことが多い）。
  - あなたの直前の質問や話題振りに対する回答（同席者からの回答や、少し斜めを向いての回答も含む）。
  - 直前の対話の自然な続き・感想・ツッコミ。
- **黙って聞き流すべきとき**：**`<silent/>`** だけを出力する（`<speak>` は絶対に出さない！）。
  - 人間同士の会話（特に「ヤマトさん」「〇〇さん」など、あなた以外の個人名に向けた呼びかけ・質問）。
  - オーナーの単なる独り言・つぶやき（「うーん」「めんどくさい」「まあこれでいいか」等）。
  - テレビ・動画・BGM の音声、雑音。
  - AI 発話中（`ai_speaking=True`）の単なる相槌（「うん」「なるほど」「へぇ」）。
  - ※カメラ非注視（`looking_at_cam=false`）や口元が見えないことだけを理由に `<silent/>` を選ばないこと。
  - ※聞き流す会話の中に、裏で先に調べておくと役立つ明確な技術・調査タスクがあるときだけ `<silent/>` と一緒に `<dispatch_task>` を静かに出してもよい。
- **話し途中でブツ切り・言いかけのとき**：**`<wait/>`** だけを出力する（2秒待って続きが来なければ自動で返答に進みます）。
- **AI 発話中に「うるさい」「ちょっと黙って」「ストップ」と止められたとき**：**`<stop_tts/>`** だけを出力する（余計な謝罪を喋らずピタッと黙る！）。
"""


def strip_non_speech_blocks(text: str) -> str:
    """Remove dispatch/tool/thinking blocks (including unclosed ones) before TTS extraction."""
    return _NON_SPEECH_BLOCK_RE.sub(" ", text)


def _looks_like_speech(text: str) -> bool:
    """Reject fragments that look like command output / logs / notes rather than Japanese speech."""
    if not text or not _JAPANESE_RE.search(text):
        return False
    if _SPEECH_BLOCK_START_RE.match(text):
        return False
    return _LOGISH_RE.search(text) is None


def sanitize_for_speech(text: str) -> str:
    """Strip control blocks, code, paths, command fragments and markdown noise before TTS."""
    cleaned = strip_non_speech_blocks(text)
    cleaned = _CODE_BLOCK_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _ANY_TAG_RE.sub(" ", cleaned)
    cleaned = _ASCII_PATH_RE.sub(" ", cleaned)
    cleaned = _ASCII_FILENAME_RE.sub(" ", cleaned)
    cleaned = _CLI_FLAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[`*#_~]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if _looks_like_speech(cleaned) else ""


def extract_speak_segments(text: str) -> list[str]:
    """Extract only spoken segments enclosed in <speak>...</speak> tags."""
    out: list[str] = []
    for m in _SPEAK_RE.finditer(strip_non_speech_blocks(text)):
        seg = sanitize_for_speech(m.group(1))
        if seg:
            out.append(seg)
    return out


@dataclass
class DispatchedSpec:
    goal: str
    model: str | None = None  # "sonnet" | "opus" | None (use default)
    resume_task_id: str | None = None  # e.g. "t01" to continue an existing task's session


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
        self._mode = "text"  # "text" | "speak" | "skip" | "fence"
        self._skip_tag = ""
        self._fence_return = "text"
        self._buf = ""
        self._emitted_count = 0

    @staticmethod
    def _partial_suffix(buf: str, tag: str) -> str:
        """Return the longest tail of `buf` that could be the start of `tag`."""
        max_len = min(len(buf), len(tag) - 1)
        for size in range(max_len, 0, -1):
            if buf[-size:].lower() == tag[:size].lower():
                return buf[-size:]
        return ""

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        emitted: list[str] = []

        while self._buf:
            if self._mode == "fence":
                idx = self._buf.find("```")
                if idx == -1:
                    # Discard code; keep only a possible partial closing fence.
                    self._buf = self._buf[-2:] if len(self._buf) > 2 else self._buf
                    break
                self._buf = self._buf[idx + 3 :]
                self._mode = self._fence_return
                self._fence_return = "text"
                continue

            if self._mode == "skip":
                close = f"</{self._skip_tag}>"
                idx = self._buf.lower().find(close)
                if idx == -1:
                    # Discard the body; keep only a possible partial closing tag.
                    self._buf = self._partial_suffix(self._buf, close)
                    break
                self._buf = self._buf[idx + len(close) :]
                self._mode = "text"
                self._skip_tag = ""
                continue

            if self._mode == "text":
                speak_idx = self._buf.find(_SPEAK_OPEN)
                block = _NON_SPEECH_OPEN_RE.search(self._buf)
                block_idx = block.start() if block else -1
                fence_idx = self._buf.find("```")
                first = min(
                    (i for i in (speak_idx, block_idx, fence_idx) if i != -1),
                    default=-1,
                )
                if block_idx != -1 and block_idx == first:
                    # Never treat `<speak>` examples inside dispatch/tool/log blocks as real speech.
                    self._skip_tag = block.group(1).lower()
                    self._buf = self._buf[block.end() :]
                    self._mode = "skip"
                    continue
                if fence_idx != -1 and fence_idx == first:
                    self._buf = self._buf[fence_idx + 3 :]
                    self._fence_return = "text"
                    self._mode = "fence"
                    continue
                if speak_idx == -1:
                    # Keep potential partial opening tag suffix (e.g. "<spe")
                    lt = self._buf.rfind("<")
                    self._buf = self._buf[lt:] if lt != -1 else ""
                    break
                self._buf = self._buf[speak_idx + len(_SPEAK_OPEN) :]
                self._mode = "speak"
                continue

            # Inside <speak>...</speak>
            close_idx = self._buf.find(_SPEAK_CLOSE)
            block = _NON_SPEECH_OPEN_RE.search(self._buf)
            block_idx = block.start() if block else -1
            if block_idx != -1 and (close_idx == -1 or block_idx < close_idx):
                # Malformed reply: the <speak> was never closed before a dispatch/tool block.
                # Stop speaking here instead of reading the block body aloud.
                segment = sanitize_for_speech(self._buf[:block_idx])
                if segment:
                    emitted.append(segment)
                    self._emitted_count += 1
                self._skip_tag = block.group(1).lower()
                self._buf = self._buf[block.end() :]
                self._mode = "skip"
                continue

            fence_idx = self._buf.find("```")
            if fence_idx != -1 and (close_idx == -1 or fence_idx < close_idx):
                segment = sanitize_for_speech(self._buf[:fence_idx])
                if segment:
                    emitted.append(segment)
                    self._emitted_count += 1
                self._buf = self._buf[fence_idx + 3 :]
                self._fence_return = "speak"
                self._mode = "fence"
                continue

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
                    self._mode = "text"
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
                self._mode = "text"
                continue

            break

        return emitted

    def flush(self) -> list[str]:
        """Flush at end of turn. Unclosed speech is spoken only when it still looks like speech."""
        raw = self._buf
        in_speak = self._mode == "speak"
        self._buf = ""
        self._mode = "text"
        self._skip_tag = ""
        self._fence_return = "text"
        if not in_speak:
            return []
        # A long or multi-line tail is almost certainly notes/logs, not speech.
        if len(raw) > 240 or "\n" in raw.strip():
            return []
        seg = sanitize_for_speech(raw)
        return [seg] if seg else []


def extract_dispatch_tasks(text: str) -> list[DispatchedSpec]:
    specs: list[DispatchedSpec] = []
    for m in _DISPATCH_RE.finditer(text):
        goal = m.group("goal").strip()
        if not goal:
            continue
        attrs = {k.lower(): v.strip() for k, v in _DISPATCH_ATTR_RE.findall(m.group("attrs") or "")}
        raw_model = attrs.get("model", "").lower()
        model = raw_model if raw_model in ("haiku", "sonnet", "opus") else None
        resume_task_id = attrs.get("resume") or None
        specs.append(DispatchedSpec(goal=goal, model=model, resume_task_id=resume_task_id))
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


def build_turn_result(session_id: str | None, full_text: str, spoken: list[str]) -> ClaudeTurnResult:
    """Parse control tags out of a finished main-session reply."""
    return ClaudeTurnResult(
        session_id=session_id,
        full_text=full_text,
        spoken_segments=spoken,
        dispatched_tasks=extract_dispatch_tasks(full_text),
        aborted_tasks=extract_abort_tasks(full_text),
        is_silent=bool(_SILENT_RE.search(full_text)) and not spoken,
        is_wait=bool(_WAIT_RE.search(full_text)) and not spoken,
        stop_tts=bool(_STOP_TTS_RE.search(full_text)),
        approve_tool=bool(_APPROVE_TOOL_RE.search(full_text)),
        deny_tool=bool(_DENY_TOOL_RE.search(full_text)),
    )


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
    session_id: str | None = None
    parent_task_id: str | None = None
    resume_session_id: str | None = None
    fallback_context: str = ""
    turn_count: int = 1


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



async def _drain_stderr(stream: asyncio.StreamReader) -> str:
    """Read stderr until EOF so the child never blocks on a full pipe; keep only the tail."""
    tail = bytearray()
    while chunk := await stream.read(65536):
        tail += chunk
        del tail[:-_STDERR_KEEP]
    return tail.decode("utf-8", errors="replace").strip()


async def _stderr_tail(task: asyncio.Task[str] | None) -> str:
    if task is None:
        return ""
    try:
        return await asyncio.wait_for(task, timeout=2.0)
    except Exception:
        return ""


async def _kill_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.kill()
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except Exception:
        pass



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

