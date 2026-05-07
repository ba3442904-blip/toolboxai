#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo ""
echo "===== SCAN START $(date) ====="

# Activate venv if it exists alongside the project, or use system python
if [ -f "$SCRIPT_DIR/venv/bin/activate" ]; then
    source "$SCRIPT_DIR/venv/bin/activate"
elif [ -f "$SCRIPT_DIR/../onnx-env/bin/activate" ]; then
    source "$SCRIPT_DIR/../onnx-env/bin/activate"
fi

cd "$SCRIPT_DIR" || exit 1

python3 -u "$SCRIPT_DIR/toolcapture.py" 2>&1

echo "===== SCAN END $(date) ====="

mkdir -p "$SCRIPT_DIR/static"
cp -f "$SCRIPT_DIR/result.jpg" "$SCRIPT_DIR/static/latest.jpg" 2>/dev/null
