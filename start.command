#!/bin/bash
# Launch the local project on macOS. No external service or install.
cd "$(dirname "$0")" || exit 1
URL="http://127.0.0.1:8765/"
if curl -fsS --max-time 1 "$URL" 2>/dev/null | grep -q "回歸曲線實驗室"; then
  open "$URL"
  exit 0
fi
if ! python3 -B -c 'import numpy' >/dev/null 2>&1; then
  echo "請先安裝 NumPy：python3 -m pip install -r requirements.txt"
  read -r -p "按 Return 離開"
  exit 1
fi
python3 -B app.py &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT INT TERM
for i in {1..20}; do
  if curl -fsS --max-time 1 "$URL" 2>/dev/null | grep -q "回歸曲線實驗室"; then
    open "$URL"
    wait "$PID"
    exit $?
  fi
  kill -0 "$PID" 2>/dev/null || exit 1
  sleep 0.2
done
echo "無法開啟程式，請檢查 8765 連接埠。"
exit 1
