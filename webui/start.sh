#!/usr/bin/env bash
# 在已有训练环境中运行。开发模式启动 Vite 和 API；生产模式由 API 提供构建产物。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-production}" in
  development)
    npm --prefix webui/frontend run dev &
    frontend_pid=$!
    trap 'kill "$frontend_pid" 2>/dev/null || true' EXIT
    python -m uvicorn webui.backend.main:app --host 127.0.0.1 --port 8000 ;;
  production)
    test -f webui/frontend/dist/index.html || { echo '请先执行 npm --prefix webui/frontend run build'; exit 1; }
    exec python -m uvicorn webui.backend.main:app --host 127.0.0.1 --port 8000 ;;
  *) echo '用法：bash webui/start.sh [development|production]'; exit 2 ;;
esac
