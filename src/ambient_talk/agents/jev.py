"""Jev (TypeSafe AI) client via Vercel AI Gateway using 3-way exclusive target choice."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class JevScores:
    is_addressed: float  # target == "to_ai" probability
    is_turn_complete: float
    is_barge_in_intent: float | None
    is_meaningful_log: float  # 1 - noise_or_tv (to_ai + to_other_or_self)
    needs_proactive_action: float
    raw: dict[str, Any]
    is_other_or_self: float = 0.0  # target == "to_other_or_self" probability
    is_noise_or_tv: float = 0.0  # target == "noise_or_tv" probability
    target_choice: str = "to_other_or_self"


BASE_QUESTIONS: dict[str, dict[str, Any]] = {
    "target": {
        "type": "choice",
        "instructions": (
            "最新発話(current_utterance)の性質を、自然な会話の流れ・履歴・カメラ情報から次の3つのうち1つに分類してください。"
            "常駐AIアシスタントの名前・呼びかけ名は `context.agent_name`（および `context.agent_aliases`）を参照すること。"
            "履歴は2つに分かれている: "
            "`ai_dialogue_history` はこれまでAIと直接対話してきた履歴、"
            "`ambient_background_log` はAIが反応していない周囲の雑談・独り言・テレビ音声などの背景ログである。"
            "カメラの `faces[].mouth_moving` は LR-ASD（音声と口元の同期モデル）による高精度な発話者判定である。"
            "ルール1(対話継続): `ai_dialogue_history` の直後の流れに対する返答・追加質問・ツッコミ・感想・確認(例:「できてるんだよね」「返事できるかなと思って」「そうそうそう」等)で、"
            "context.seconds_since_last_ai_reply が20秒以内で、映っている人物の looking_at_cam=true かつ mouth_moving=true なら `to_ai`。"
            "ルール2(明確な呼びかけ・質問): 周囲が静かな1人状態や背景音中でも、"
            "`context.agent_name` / `context.agent_aliases` の名前や「おーい」「もしもし」「聞こえる？」「ね、聞いてた？」「お前はどう思う？」「〜調べて」などAIへの呼びかけ・質問・依頼なら `to_ai`。"
            "ルール3(独り言・人間同士): オーナーが画面を見て呟いた感想・独り言（「うーん」「どうしよっかな」「めんどくさい」等）や、"
            "人間同士の会話は、PC画面を見て looking_at_cam=true になっていても `to_other_or_self`。"
            "ルール4(テレビ・雑音): `ambient_background_log` と連続するテレビ/動画の解説・CM・無関係な周囲の他人の声、"
            "または明確な呼びかけでなく映っている人物の mouth_moving がすべて false なら `noise_or_tv`。"
            "current_utterance.kana も参照して同音異義語の誤変換を補正すること。"
        ),
        "criteria": {
            "to_ai": "常駐AIアシスタントに向けられた呼びかけ・質問・作業依頼・直前AI応答への返答や対話継続",
            "to_other_or_self": "人間同士の会話やオーナーの独り言・つぶやき（AI宛てではないが記憶ログに残す価値がある）",
            "noise_or_tv": "テレビ・動画の音声、BGM、無関係な周囲の雑音、意味のないノイズや聞き取れない断片",
        },
    },
    "is_turn_complete": {
        "type": "boolean",
        "instructions": (
            "話者は言いかけ・言い淀み・文の途中でブツ切りになった状態ではなく、"
            "一区切り話し終えてAIが応答または処理を開始してよい状態か。"
            "助詞や接続詞で途切れている(例:「〜なんだけど」「えっと、」「昨日のテスト、今」)場合はfalseとする。"
        ),
    },
    "needs_proactive_action": {
        "type": "boolean",
        "instructions": (
            "AIに直接話しかけられていなくても(人間同士の会話や独り言でも)、"
            "「仕様や公式ドキュメントを調べたい」「エラーやテストの原因を知りたい」「後で実装・準備すべきタスクがある」など、"
            "AIが黙って裏で先回り調査や下準備のサブエージェントを立ち上げておくと役立つ明確な技術・作業トピックか。"
            "テレビ音声・単なる雑談・感想・挨拶・相槌・日常の世間話はfalseとする。"
        ),
    },
}

BARGE_IN_QUESTION: dict[str, Any] = {
    "type": "boolean",
    "instructions": (
        "AIが現在発話中である。話者の発話は「うん」「なるほど」「へぇ」などの単なる相槌ではなく、"
        "AIの発話を止めて割り込む意図(訂正・停止・別の質問・話題転換)があるか。"
    ),
}


class JevClient:
    def __init__(self, api_key: str, endpoint: str, model: str = "typesafe-ai/jev") -> None:
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model

    async def evaluate(self, facts: dict[str, Any], *, ai_speaking: bool = False) -> JevScores:
        if not self.api_key:
            raise ValueError("AI_GATEWAY_API_KEY is not configured")

        questions = dict(BASE_QUESTIONS)
        if ai_speaking:
            questions["is_barge_in_intent"] = BARGE_IN_QUESTION

        payload = {
            "model": self.model,
            "state": json.dumps(facts, ensure_ascii=False),
            "questions": questions,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(self.endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        answers = data.get("answers", {})

        def _prob(key: str) -> float:
            item = answers.get(key, {})
            val = item.get("probability")
            return float(val) if val is not None else 0.0

        target_ans = answers.get("target", {})
        probs = target_ans.get("probabilities", {}) if isinstance(target_ans, dict) else {}
        p_ai = float(probs.get("to_ai", 0.0))
        p_other = float(probs.get("to_other_or_self", 0.0))
        p_noise = float(probs.get("noise_or_tv", 0.0))
        target_choice = str(target_ans.get("choice", "to_other_or_self")) if isinstance(target_ans, dict) else "to_other_or_self"
        # Meaningful log probability = human speech (to_ai + to_other_or_self)
        p_meaningful = round(max(0.0, min(1.0, p_ai + p_other)), 4)

        return JevScores(
            is_addressed=p_ai,
            is_turn_complete=_prob("is_turn_complete"),
            is_barge_in_intent=_prob("is_barge_in_intent") if ai_speaking else None,
            is_meaningful_log=p_meaningful,
            needs_proactive_action=_prob("needs_proactive_action"),
            raw=data,
            is_other_or_self=p_other,
            is_noise_or_tv=p_noise,
            target_choice=target_choice,
        )

    async def classify_filler(self, text: str) -> str:
        """Fast 4-way classification for pre-reply filler: none / neutral / positive / negative."""
        if not self.api_key or not text.strip():
            return "none"
        payload = {
            "model": self.model,
            "state": json.dumps({"utterance": text}, ensure_ascii=False),
            "questions": {
                "filler": {
                    "type": "choice",
                    "options": ["none", "neutral", "positive", "negative", "thinking"],
                    "description": (
                        "Should the AI play a short filler/backchannel before replying? "
                        "thinking=question/request needing thought, neutral=normal statement, "
                        "positive=affirmative/empathy, negative=concern/difficulty, none=monologue/TV/ignore."
                    ),
                }
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.post(self.endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            ans = (data.get("answers") or {}).get("filler") or {}
            choice = str(ans.get("choice") or "none").lower()
            if choice in ("neutral", "positive", "negative", "thinking"):
                return choice
        except Exception:
            pass
        return "none"
