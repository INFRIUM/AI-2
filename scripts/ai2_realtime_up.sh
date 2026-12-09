#!/usr/bin/env bash
# Start the AI2 realtime server and its ngrok tunnel together. Ctrl+C stops both.
# Settings come from .env.ai2_realtime in the repo root (not committed):
#   AI2_BE_INGEST_URL, AI2_BE_TOKEN, AI2_INGEST_TOKEN, AI2_PUBLIC_DOMAIN, AI2_PORT (default 8003)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$ROOT/.env.ai2_realtime"
LOG_DIR="$ROOT/.ai2_runtime"
cd "$ROOT"

if [ ! -f "$ENV_FILE" ]; then
  echo "설정 파일이 없습니다: $ENV_FILE" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a
PORT="${AI2_PORT:-8003}"

for v in AI2_INGEST_TOKEN AI2_PUBLIC_DOMAIN; do
  if [ -z "${!v:-}" ]; then
    echo "설정 파일에 $v 가 없습니다" >&2
    exit 1
  fi
done
if [ -z "${AI2_BE_INGEST_URL:-}" ]; then
  echo "주의: AI2_BE_INGEST_URL 이 없어 BE로 보내지 않고 결과만 쌓습니다" >&2
fi
if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "포트 $PORT 를 이미 쓰고 있습니다. 먼저 끄세요: lsof -iTCP:$PORT -sTCP:LISTEN" >&2
  exit 1
fi
if pgrep -x ngrok >/dev/null 2>&1; then
  echo "다른 ngrok 이 이미 실행 중입니다. 먼저 끄세요: pkill -x ngrok" >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
SERVER_LOG="$LOG_DIR/server.log"
NGROK_LOG="$LOG_DIR/ngrok.log"
PIDS=()

cleanup() {
  echo
  echo "AI② 서버와 ngrok 을 끕니다"
  for p in "${PIDS[@]:-}"; do
    [ -n "$p" ] && kill "$p" 2>/dev/null || true
  done
  pkill -f "tail -n 0 -F $SERVER_LOG" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

.venv/bin/python -m uvicorn --factory src.hw_realtime.app:create_app \
  --host 127.0.0.1 --port "$PORT" >>"$SERVER_LOG" 2>&1 &
PIDS+=($!)

for _ in $(seq 1 40); do
  curl -s "http://127.0.0.1:$PORT/api/v1/ai2/health" >/dev/null 2>&1 && break
  sleep 0.25
done
if ! curl -s "http://127.0.0.1:$PORT/api/v1/ai2/health" >/dev/null 2>&1; then
  echo "AI② 서버가 뜨지 않았습니다. 로그: $SERVER_LOG" >&2
  tail -20 "$SERVER_LOG" >&2
  exit 1
fi

ngrok http "$PORT" --url "https://$AI2_PUBLIC_DOMAIN" --log stdout >>"$NGROK_LOG" 2>&1 &
PIDS+=($!)

PUBLIC=""
for _ in $(seq 1 40); do
  PUBLIC=$(curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null |
    python3 -c "import sys,json;t=json.load(sys.stdin).get('tunnels',[]);print(t[0]['public_url'] if t else '')" 2>/dev/null || true)
  [ -n "$PUBLIC" ] && break
  sleep 0.25
done
if [ -z "$PUBLIC" ]; then
  echo "ngrok 이 열리지 않았습니다. 로그: $NGROK_LOG" >&2
  tail -20 "$NGROK_LOG" >&2
  exit 1
fi

echo "AI② 실시간 서버 실행 중 (Ctrl+C로 둘 다 끔)"
echo "  내부 주소     http://127.0.0.1:$PORT"
echo "  외부 주소     $PUBLIC"
echo "  AI① 수신 주소 $PUBLIC/api/v1/ai1/b2-messages"
echo "  상태 확인     $PUBLIC/api/v1/ai2/health"
echo "  BE 전송       ${AI2_BE_INGEST_URL:-(없음)}"
echo "  로그          $SERVER_LOG, $NGROK_LOG"

echo
echo "---- 요청 기록 (GET/POST, AI① 메시지, BE 전송) ----"
tail -n 0 -F "$SERVER_LOG" 2>/dev/null | awk -f "$ROOT/scripts/ai2_log_color.awk" &
PIDS+=($!)

while kill -0 "${PIDS[0]}" 2>/dev/null && kill -0 "${PIDS[1]}" 2>/dev/null; do
  sleep 1
done
echo "AI② 서버 또는 ngrok 이 멈췄습니다. 로그를 확인하세요." >&2
