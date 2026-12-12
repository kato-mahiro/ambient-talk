"""Background sub-agent task dispatch, deduplication, and completion reporting."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from ..agents.protocol import BackgroundTask


class SubagentMixin:
    """Manages dispatching, deduplicating, aborting, and reporting background agent tasks."""

    def _spawn_subagent_actions(self, aborted: list[str], dispatched: list[Any], *, proactive: bool) -> None:
        """Run start/stop confirmations in the background so the current turn can finish."""
        task = asyncio.create_task(
            self._apply_subagent_actions(aborted, dispatched, proactive=proactive)
        )
        self._subagent_action_tasks.add(task)
        task.add_done_callback(self._subagent_action_tasks.discard)

    async def _apply_subagent_actions(self, aborted: list[str], dispatched: list[Any], *, proactive: bool) -> None:
        """Confirm with the owner, then stop/start background sub-agents (one at a time)."""
        async with self._subagent_action_lock:
            for abort_target in aborted:
                task_obj = self.opus_manager.tasks.get(abort_target)
                stop_label = task_obj.goal if task_obj is not None and task_obj.goal else abort_target
                if not await self._confirm_subagent_action("stop", stop_label):
                    self._log(f"  [OPUS ABORT SKIP] 確認が取れないため停止しません: {abort_target}")
                    continue
                stopped = await self.opus_manager.abort(abort_target)
                self._log(f"  [OPUS ABORT] {abort_target} -> stopped={stopped}")
            for spec in dispatched:
                resume_id = getattr(spec, "resume_task_id", None)
                parent_task = self.opus_manager.tasks.get(resume_id) if resume_id else None
                if parent_task is not None and parent_task.status == "running":
                    self._log(
                        f"  ⏭️ [DISPATCH SKIP] {resume_id} はまだ実行中のため継続起動しません: {spec.goal[:60]}"
                    )
                    continue
                if self._is_duplicate_dispatch(spec.goal, resume_task_id=resume_id):
                    continue
                self_mod = self._is_self_modification_goal(spec.goal) or (
                    parent_task is not None and self._is_self_modification_goal(parent_task.goal)
                )
                confirm_goal = (
                    f"{resume_id} の継続: {spec.goal}"
                    if parent_task is not None
                    else spec.goal
                )
                if not await self._confirm_subagent_action(
                    "start", confirm_goal, self_modification=self_mod
                ):
                    self._log(f"  [DISPATCH SKIP] 確認が取れないため起動しません: {spec.goal[:60]}")
                    continue
                task = self.opus_manager.dispatch(
                    spec.goal,
                    model=spec.model,
                    proactive=proactive,
                    resume_task_id=resume_id,
                )
                kind_label = "先回り" if proactive else "依頼"
                if task.parent_task_id:
                    self._log(
                        f"  🚀 [{task.model.upper()} {task.task_id} 継続起動({kind_label}, <- {task.parent_task_id})] {spec.goal}"
                    )
                else:
                    self._log(f"  🚀 [{task.model.upper()} {task.task_id} 起動({kind_label})] {spec.goal}")

    @staticmethod
    def _goal_bigrams(text: str) -> set[str]:
        norm = "".join(ch for ch in (text or "").lower() if ch.isalnum())
        return {norm[i : i + 2] for i in range(len(norm) - 1)} if len(norm) >= 2 else ({norm} if norm else set())

    def _task_status_lines(self) -> str:
        """Running tasks plus recently finished ones, so the main session can avoid duplicates or resume them."""
        now = time.monotonic()
        window = float(getattr(self.settings, "recent_tasks_window_sec", 900.0))
        lines: list[str] = []
        for t in list(self.opus_manager.tasks.values()):
            lineage = f"<-{t.parent_task_id}" if t.parent_task_id else ""
            if t.status == "running":
                lines.append(
                    f"  {t.task_id}{lineage} [実行中 {int(now - t.started_at)}秒] {t.goal[:60]} ({t.current_step})"
                )
            elif t.status in ("completed", "failed", "aborted") and t.finished_at and now - t.finished_at <= window:
                if t.status == "aborted":
                    state = "中断"
                else:
                    state = "報告済み" if t.reported else "結果あり・未報告"
                resumable = ", 継続可"
                lines.append(
                    f"  {t.task_id}{lineage} [{t.status} {int(now - t.finished_at)}秒前, {state}{resumable}] {t.goal[:60]}"
                )
        return "\n".join(lines) if lines else "なし"

    def _is_duplicate_dispatch(self, goal: str, *, resume_task_id: str | None = None) -> bool:
        """True (and log) when a running / finished-but-unreported recent task has a near-identical goal."""
        threshold = float(getattr(self.settings, "dispatch_dedup_threshold", 0.6))
        if threshold <= 0:
            return False
        window = float(getattr(self.settings, "dispatch_dedup_window_sec", 900.0))
        now = time.monotonic()
        new_grams = self._goal_bigrams(goal)
        if not new_grams:
            return False
        for t in list(self.opus_manager.tasks.values()):
            if resume_task_id and t.task_id == resume_task_id and t.status != "running":
                continue
            if t.status == "running":
                pass
            elif t.status in ("completed", "failed") and not t.reported:
                pass
            else:
                continue
            if now - t.started_at > window:
                continue
            old_grams = self._goal_bigrams(t.goal)
            if not old_grams:
                continue
            sim = len(new_grams & old_grams) / len(new_grams | old_grams)
            if sim >= threshold:
                state = "実行中" if t.status == "running" else "結果報告待ち"
                self._log(f"  ⏭️ [DISPATCH SKIP] {t.task_id}（{state}）と重複 (類似度 {sim:.2f}) のため起動しません: {goal[:60]}")
                return True
        return False

    async def _on_task_update(self, task: BackgroundTask) -> None:
        # Status polling by TUI picks up task updates; log notable transitions
        if task.task_id not in self._seen_task_ids:
            self._seen_task_ids.add(task.task_id)
            self.cues.play("task_start")
        if task.status in ("completed", "failed"):
            if task.task_id not in self._done_task_ids:
                self._done_task_ids.add(task.task_id)
                self.cues.play("task_done")
            self._log(f"  📦 [OPUS {task.task_id} {task.status}] {task.goal[:50]}")

    async def _on_task_complete(self, task: BackgroundTask) -> None:
        """Queue the finished task; the arbiter offers it ("いま話してもいい？") once it is quiet."""
        if self._stopped or task.reported or task.status == "aborted":
            return
        if self._reports.add(task):
            where = "ACTIVE: 沈黙を待って確認" if self.mode == "ACTIVE" else "SLEEP: 起床後に確認"
            self._log(f"[ARBITER] {task.task_id} の完了報告を待ち行列に追加 ({where}, 待ち {len(self._reports)} 件)")

    async def _flush_pending_reports(self) -> None:
        pending = self.opus_manager.pending_reports
        added = sum(1 for task in pending if self._reports.add(task))
        if added:
            self._log(f"[SYS] 未報告の完了タスク {added} 件を報告待ち行列に入れました（静かになったら1件ずつ確認します）")

    async def _report_task(self, task: BackgroundTask, *, approved: bool = False) -> None:
        if task.reported or task.status == "aborted":
            return
        task.reported = True
        kind = "先回り裏調査" if task.proactive else "裏タスク"
        if approved:
            instruction = (
                f"{self.settings.agent_name}は先に「この話をしていい？」と確認し、ユーザーから了承をもらいました。"
                "結果の要点を自然な話し言葉(2〜3文)で、<speak>...</speak> の中に話してください。"
                "「話していい？」の確認は繰り返さないでください。"
            )
        else:
            instruction = "ユーザーへ自然な短い話し言葉(1〜2文)で、<speak>...</speak> の中に完了報告を書いてください。"
        parent_note = f", 前回 {task.parent_task_id} の継続" if task.parent_task_id else ""
        prompt = (
            f"[TASK_COMPLETED]\n"
            f"タスクID: {task.task_id} ({kind}, status={task.status}{parent_note})\n"
            f"内容: {task.goal}\n"
            f"結果:\n{task.result_text[:1500]}\n\n"
            f"{instruction}"
        )

        async def _on_speak(seg: str) -> None:
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", self.settings.agent_name, seg)
            await self.tts.enqueue(seg)

        self._report_in_progress = True
        try:
            res = await self.claude_main.send(prompt, silent_mode=False, on_speak=_on_speak)
            if res.cancelled and not res.spoken_segments:
                # Barge-in before anything was said: keep the report for the next quiet stretch.
                task.reported = False
                self._reports.requeue_front(task)
                self._log(f"[ARBITER] {task.task_id} の報告が中断されたため待ち行列に戻しました")
                return
            if res.spoken_segments:
                now_reply = time.monotonic()
                self._last_ai_reply_ts = now_reply
                self._ai_dialogue_history.append(
                    {
                        "role": "ai",
                        "speaker_label": "AI",
                        "text": " ".join(res.spoken_segments),
                        "ts": now_reply,
                    }
                )
        except Exception as exc:
            self._log(f"[REPORT ERR] {exc}")
        finally:
            self._report_in_progress = False
