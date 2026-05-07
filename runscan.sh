#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCK="/tmp/toolbox_ai_running.lock"

# ---- FORCE GUI ENV (needed to pop windows) ----
export DISPLAY=${DISPLAY:-:0}
if [ -f "$HOME/.Xauthority" ]; then
    export XAUTHORITY="$HOME/.Xauthority"
fi

# ---- PREVENT DOUBLE-RUNS ----
if [ -f "$LOCK" ]; then
    echo "Scan already running (lock exists)"
    exit 0
fi
touch "$LOCK"

echo ""
echo "===== SCAN START $(date) ====="

# ---- ACTIVATE ENV + CD ----
if [ -f "$SCRIPT_DIR/venv/bin/activate" ]; then
    source "$SCRIPT_DIR/venv/bin/activate"
elif [ -f "$SCRIPT_DIR/../onnx-env/bin/activate" ]; then
    source "$SCRIPT_DIR/../onnx-env/bin/activate"
fi

cd "$SCRIPT_DIR" || exit 1

# ---- OPEN A TERMINAL THAT FOLLOWS OUTPUT (if possible) ----
TERM_CMD=""
command -v lxterminal >/dev/null 2>&1 && TERM_CMD="lxterminal -e"
command -v xterm >/dev/null 2>&1 && [ -z "$TERM_CMD" ] && TERM_CMD="xterm -e"
command -v mate-terminal >/dev/null 2>&1 && [ -z "$TERM_CMD" ] && TERM_CMD="mate-terminal --"
command -v gnome-terminal >/dev/null 2>&1 && [ -z "$TERM_CMD" ] && TERM_CMD="gnome-terminal --"

# ---- RUN THE SCAN ----
python3 -u "$SCRIPT_DIR/toolcapture.py" 2>&1
RET=$?

# ---- OPEN THE IMAGE (detached) ----
if command -v xdg-open >/dev/null 2>&1; then
    setsid xdg-open "$SCRIPT_DIR/result.jpg" >/dev/null 2>&1 &
fi

echo "===== SCAN END $(date) (exit $RET) ====="
rm -f "$LOCK"
exit $RET
