#!/usr/bin/env bash
# ambient-talk 再起動スクリプト（常駐プロセス `uv run ambient-talk run` を停止→同じ方法で再起動）
# 使い方: scripts/restart.sh   （自動で setsid nohup により切り離して実行される）
# ログ: logs/restart.log（アプリ本体の標準出力は logs/ambient-talk.stdout.log）
# sudo / systemctl は使わない。
set -u

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$PROJECT_DIR/scripts/restart.sh"
LOG="$PROJECT_DIR/logs/restart.log"
APP_OUT="$PROJECT_DIR/logs/ambient-talk.stdout.log"
PATTERN="ambient-talk run"
mkdir -p "$PROJECT_DIR/logs"

# --- 切り離し: ドロシー（アプリ子プロセス）から呼ばれても、アプリ停止に巻き込まれないようにする ---
if [ "${AMBIENT_RESTART_DETACHED:-}" != "1" ]; then
    AMBIENT_RESTART_DETACHED=1 setsid nohup bash "$SELF" >>"$LOG" 2>&1 < /dev/null &
    echo "restart.sh: 切り離して実行を開始しました (log: $LOG)"
    exit 0
fi

log() { echo "$(date '+%F %T') [restart] $*" >> "$LOG"; }

# 自分自身と祖先プロセスは停止対象から除外する
declare -A SKIP
p=$$
while [ -n "$p" ] && [ "$p" -gt 1 ]; do
    SKIP[$p]=1
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
done

find_pids() {
    local pid
    for pid in $(pgrep -f "$PATTERN" 2>/dev/null); do
        [ -n "${SKIP[$pid]:-}" ] && continue
        # 実体が uv / ambient-talk の run プロセスのみ（bash -c 等の巻き込み防止）
        local comm; comm=$(ps -o comm= -p "$pid" 2>/dev/null)
        case "$comm" in uv|python*|ambient-talk) echo "$pid" ;; esac
    done
}

log "=== 再起動開始 ==="
sleep 1   # 呼び出し元の応答が終わるのを少し待つ

PIDS=$(find_pids)
if [ -n "$PIDS" ]; then
    log "既存プロセスへ SIGTERM: $(echo $PIDS)"
    kill -TERM $PIDS 2>/dev/null
    for _ in $(seq 1 20); do
        sleep 1
        [ -z "$(find_pids)" ] && break
    done
    LEFT=$(find_pids)
    if [ -n "$LEFT" ]; then
        log "停止しないため SIGKILL: $(echo $LEFT)"
        kill -KILL $LEFT 2>/dev/null
        sleep 2
    fi
    log "既存プロセス停止完了"
else
    log "既存プロセスなし（新規起動のみ）"
fi

# --- 起動（元と同じ: プロジェクト直下で `uv run ambient-talk run`）---
cd "$PROJECT_DIR" || { log "ERROR: cd 失敗"; exit 1; }
# 動作中だけサスペンドを抑止する（アプリ終了で systemd-inhibit も終了し自動解除される）
log "起動: systemd-inhibit --what=sleep uv run ambient-talk run"
: > "$APP_OUT"
setsid nohup systemd-inhibit --what=sleep --who=ambient-talk --why="voice agent running" --mode=block \
    uv run ambient-talk run >>"$APP_OUT" 2>&1 < /dev/null &
NEWPID=$!

# --- 起動確認 ---
sleep 8
if kill -0 "$NEWPID" 2>/dev/null && [ -n "$(find_pids)" ]; then
    log "OK: 起動確認 (pid=$NEWPID, 実プロセス: $(echo $(find_pids)))"
    exit 0
fi
log "NG: 起動直後にプロセスが終了しました。$APP_OUT の末尾:"
tail -n 20 "$APP_OUT" >> "$LOG" 2>/dev/null
exit 1
