# G1D Sim2Real: tactile probe manipulation policies

Unitree G1-D + BrainCo Revo2 ultrasound-probe research policies exported from
our MuJoCo experiments. This repository contains **trained weights and an
offline/observation-only inference interface**, not a finished real-robot driver.
No script in this repository transmits commands to a robot.

## What is included

| Model | Purpose | Input / output |
|---|---|---|
| `scan_tactile` | PPO normal-motion feedback during scanning | 720 floats / 1 normalized normal-velocity action |
| `scan_no_tactile` | Separately trained no-tactile comparison | Same dimensions, tactile channels masked |
| `grasp_initializer` | Archived near-object probe grasp initialization | Native SB3 weights plus their paired normalization |

Each scanning actor is exported without its privileged critic as `actor.pt`.
Native SB3 weights are also preserved byte-for-byte. `manifest.json` records
file hashes, source checkpoint identities, schemas and export parity checks.
The inference path needs only NumPy and PyTorch; CUDA, MuJoCo, Isaac and SonoGym
are not required. Large compiled scenes, datasets, logs and historical
checkpoints are intentionally not included.

**Important distinction:** the most recent SonoGym left-bottle/right-probe
pickup and gel-squeeze demonstration is scripted IK with visual attachment.
It is not a trained RL model and is not represented by these policy weights.

## On another computer

```bash
git clone https://github.com/MedicalWU/G1D_Sim2Real.git
cd G1D_Sim2Real
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python scripts/replay_policy.py --model scan_tactile --smoke
python scripts/replay_policy.py --model scan_no_tactile --smoke
python -m unittest discover -s tests -v
```

The smoke test verifies the bundle hashes and checks exported actor predictions
against reference predictions. Its supplied fixture is **synthetic software
test data**, not a recorded human scan or physical validation.

For a previously constructed observation log:

```bash
python scripts/replay_policy.py \
  --model scan_tactile \
  --input your_actor_log.npz \
  --output outputs/shadow_predictions.json
```

The NPZ must contain `actor` with shape `(N, 720)` in exactly the documented
training order, plus optional `timestamps_s`. Predictions are advisory records;
they are not joint targets or permission to actuate hardware. See each
`artifacts/*/schema.json`, [deployment stages](DEPLOYMENT.md) and
[model limitations](MODEL_CARD.md).

## What still needs to be adapted

The actor still needs geometry such as the probe/surface normal, gap and
orientation error. These were privileged values during training. Real sensors,
calibration and estimation must supply equivalent quantities; setting missing
values to zero is not an implemented sim-to-real method. Five simulated touch
scalars are not a calibrated mapping of the BrainCo sensor array.

The G1-D communication interface, hand SDK, joint map, FK/Jacobian controller,
independent stop system and real sensor calibration are not included or
validated. Start with offline replay and observation-only integration using
an independently verified hardware interface. No laptop teleoperation interface
is assumed to be working yet. Do not connect these research outputs
directly to people. Simulation force targets and stops are not clinical limits.

## Provenance and licensing

`MODEL_CARD.md` documents exactly which experiments these artifacts represent.
This repository does not redistribute third-party robot/anatomy meshes, GAN
weights, SDKs or the complete training workspace. No new open-source license is
asserted by this export; redistribution terms must be confirmed by the owner.
Dependencies retain their respective licenses. Only load model artifacts from
a trusted source: checksums detect accidental changes, not malicious origin.
