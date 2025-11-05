# PandaOpenCabinet PPO Policy Visualization

View and evaluate your trained PPO policy for the PandaOpenCabinet environment locally using MuJoCo.

## Training Configuration

This setup is configured for the following training parameters:

**Environment Config:**
- Action scale: 0.04
- Control dt: 0.02
- Simulation dt: 0.005
- Episode length: 150 steps

**PPO Config:**
- Batch size: 512
- Num envs: 2048
- Policy network: 4 layers × 32 units
- Value network: 5 layers × 256 units
- Observation normalization: Enabled
- Total timesteps: 40M

## Setup Instructions

### 1. Create Python Environment

```bash
python3 -m venv ~/mujoco_env
source ~/mujoco_env/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU support (recommended):
```bash
pip install "jax[cuda12]>=0.4.20"
```

### 3. Install MuJoCo Playground

```bash
cd ~
git clone https://github.com/unitreerobotics/unitree_rl_mugym.git
pip install -e ~/unitree_rl_mugym
```

### 4. Verify Checkpoint Structure

Your checkpoint should already be in place at:
```
PandaOpenCabinetPPOTrain/
└── pandaopencabinet_checkpoint/
    ├── config.json
    └── 000040304640/  (or other timestep folders)
        ├── ppo_network_config.json
        └── ... (checkpoint data)
```

## Usage

### Interactive Viewer (Recommended)

Launch the interactive MuJoCo viewer to watch your policy in real-time:

```bash
./run.sh
# Select option 1
```

Or directly:
```bash
python3 viewer.py
```

**Controls:**
- Left Mouse: Rotate camera
- Right Mouse: Pan camera
- Scroll Wheel: Zoom
- Double-click: Track body
- ESC: Exit

### Render Videos

Generate MP4 videos of policy episodes:

```bash
./run.sh
# Select option 2, enter number of episodes
```

Or directly:
```bash
python3 render.py 3  # Render 3 episodes
```

Videos are saved to `videos/` directory.

### Test Policy Performance

Evaluate policy over 5 episodes and report statistics:

```bash
./run.sh
# Select option 3
```

Or directly:
```bash
python3 test_policy.py
```

## Expected Performance

For a well-trained policy (40M steps):
- Average episode reward: 800-1500
- Episode length: 100-150 steps
- Task success rate: >70%

## Troubleshooting

### Import Errors
If you see `ModuleNotFoundError: No module named 'mujoco_playground'`:
```bash
# Ensure unitree_rl_mugym is installed
pip install -e ~/unitree_rl_mugym
```

### Display Issues
If the viewer doesn't open:
```bash
# Ensure you have X11 forwarding or a display server
export MUJOCO_GL=glfw
```

### Checkpoint Not Found
If you see "ERROR: No checkpoints found":
- Verify your checkpoint directory exists: `ls -la pandaopencabinet_checkpoint/`
- Check for numbered subdirectories (e.g., 000040304640/)

## File Structure

```
PandaOpenCabinetPPOTrain/
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── run.sh                          # Interactive launcher
├── viewer.py                       # Real-time MuJoCo viewer
├── render.py                       # Video renderer
├── test_policy.py                  # Performance evaluation
├── pandaopencabinet_checkpoint/    # Your trained policy
│   ├── config.json
│   └── 000040304640/
└── videos/                         # Generated videos (auto-created)
```

## Reference

This workflow is based on: https://github.com/julienokumu/FrankaEmikaPPOTrain
