#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
PORT=8000

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "未找到项目虚拟环境：${PYTHON_BIN}"
  echo "请先创建 .venv 并安装项目依赖。"
  exit 1
fi

listening_pids="$(lsof -nP -tiTCP:${PORT} -sTCP:LISTEN 2>/dev/null || true)"

if [[ -n "${listening_pids}" ]]; then
  echo "端口 ${PORT} 已被占用，正在停止原进程："
  while IFS= read -r process_id; do
    [[ -z "${process_id}" ]] && continue
    echo "  PID ${process_id}"
    kill -TERM "${process_id}" 2>/dev/null || true
  done <<< "${listening_pids}"

  for _ in {1..20}; do
    remaining_pids="$(lsof -nP -tiTCP:${PORT} -sTCP:LISTEN 2>/dev/null || true)"
    [[ -z "${remaining_pids}" ]] && break
    sleep 0.1
  done

  remaining_pids="$(lsof -nP -tiTCP:${PORT} -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "${remaining_pids}" ]]; then
    echo "原进程未正常退出，正在强制停止："
    while IFS= read -r process_id; do
      [[ -z "${process_id}" ]] && continue
      echo "  PID ${process_id}"
      kill -KILL "${process_id}" 2>/dev/null || true
    done <<< "${remaining_pids}"
  fi
fi

cd "${PROJECT_DIR}"

echo "正在启动 Gomoku：http://127.0.0.1:${PORT}"
exec "${PYTHON_BIN}" -m uvicorn gomoku.web.app:app \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --reload

