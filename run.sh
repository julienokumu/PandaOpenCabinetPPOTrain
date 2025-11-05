#!/bin/bash
# PandaOpenCabinet Policy Viewer

PYTHON="$HOME/mujoco_env/bin/python3"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================="
echo "     PandaOpenCabinet Policy Viewer"
echo "=========================================="
echo ""

# Check Python environment
if [ ! -f "$PYTHON" ]; then
    echo "ERROR: Python environment not found at $PYTHON"
    echo "Please ensure mujoco_env is correctly installed."
    exit 1
fi

# Check checkpoints
if [ -z "$(ls -A "$SCRIPT_DIR/pandaopencabinet_checkpoint" 2>/dev/null)" ]; then
    echo "ERROR: No checkpoints found in pandaopencabinet_checkpoint/ directory"
    echo ""
    echo "Setup Instructions:"
    echo "  1. Ensure your trained checkpoint exists"
    echo "  2. Place it in: $SCRIPT_DIR/pandaopencabinet_checkpoint/"
    echo "  3. Run this script again"
    echo ""
    exit 1
fi

echo "✓ Environment verified"
echo "✓ Checkpoint detected"
echo ""
echo "Select mode:"
echo "  1) Interactive viewer (real-time visualization)"
echo "  2) Render to video (save MP4 files)"
echo "  3) Test policy performance"
echo ""
read -p "Choice [1]: " choice
choice=${choice:-1}

case $choice in
    1)
        echo ""
        echo "Launching interactive viewer..."
        "$PYTHON" "$SCRIPT_DIR/viewer.py"
        ;;
    2)
        echo ""
        read -p "Number of episodes to render [3]: " num_eps
        num_eps=${num_eps:-3}
        echo ""
        echo "Rendering $num_eps episodes..."
        "$PYTHON" "$SCRIPT_DIR/render.py" $num_eps
        ;;
    3)
        echo ""
        echo "Testing policy performance..."
        "$PYTHON" "$SCRIPT_DIR/test_policy.py"
        ;;
    *)
        echo "Invalid selection"
        exit 1
        ;;
esac
