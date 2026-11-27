# Deployment stages: first observe, then validate on a phantom

## 1. Verify that the policy package works

Clone the repository, install it and run both `replay_policy.py --smoke` commands
from the README. Preserve the manifest and model SHA256s. The small MLPs can
run on CPU; moving them to a laptop does not require copying the original
training environment or the 173 MiB compiled simulation scenes.

This release is a portable inference bundle, not a self-contained MuJoCo
training-scene archive. Original simulation evaluation requires the separately
retained source workspace and its exact scene/reset dependencies.

## 2. Establish a hardware interface in read-only mode

No working laptop teleoperation stack is assumed. First identify the laptop
OS, robot network connection and official G1-D/Revo2 SDK versions. Establish
timestamped arm/hand joint-state and tactile reads without publishing commands.
Do not allow the policy process to publish robot commands. Confirm the model,
SDK/firmware version, joint order, radians versus degrees, signs, zero positions,
coordinate frames, units and update periods using the actual hardware.

The scanning model expects 50 Hz observations, 8 frames in oldest-to-newest
order, 90 values per frame. A reset repeats the initial frame 8 times.
Its five sensor channels are thumb, index, middle, ring and pinky. A real
BrainCo array must be mapped and calibrated; summing arbitrary taxels and
calling the result newtons is not justified. Match the baseline, difference,
clipping, delay and scaling definitions in `schema.json`.

## 3. Supply the geometry and validate observation parity

Training actor inputs include surface normal/tangent, probe-window gap,
probe orientation error and path/reference state. These quantities must come
from calibrated external perception/estimation on hardware. They are not
available from the hand's tactile values alone. Camera intrinsics, depth/RGB
alignment, camera-to-robot extrinsics, tool/window frame and timestamps must
be measured and validated before replacing privileged geometry.

Build the exact actor vector using the schema, then replay it through the
portable actor. Plot requested actions and compare the observation ranges with
simulation logs. Do not substitute zero for an unavailable field. Reject
missing, stale, out-of-order and nonfinite measurements and resolve the cause.

## 4. Interpret the output correctly

The single PPO action is normalized normal velocity, not 7 arm joint commands
and not a force setpoint. In the simulation, positive is away from the surface,
negative approaches it; a reference rate limiter changes the action by at most
0.15 per 20 ms step, then scales by 0.004 m/s. These are **training reference
parameters, not calibrated hardware safety limits**.

The original controller combines that normal component with an externally
specified tangential scan and orientation tracking through damped Jacobian IK.
The fingers retain their established grasp targets. A hardware controller must
implement and validate the corresponding FK/Jacobian, tool frame and low-level
command semantics. Do not reinterpret this actor as an end-to-end RGB policy,
joint-space policy or a general medical scan planner.

## 5. Validate contact on a soft phantom only after independent safeguards

Before any autonomous motion, verify independent stop/estop, joint/workspace
limits, sensor/communication watchdogs, collision response and tool retention.
Use an independently calibrated contact-force measurement for evaluation;
fingertip tactile values do not uniquely determine tool-end contact force.
Start with isolated no-contact movement, then a soft phantom under supervision.

Compare tactile and no-tactile policies with identical tasks and report contact
loss, peak force, force error, completed coverage, grasp slip and failed runs.
Do not copy simulation thresholds as medical limits. No human-subject or
clinical operation is implemented or approved by this repository.

## Next information needed from the laptop

- OS/version, robot connection method and available official SDKs; if an
  existing teleoperation project is available, its repository/start commands
  without passwords or tokens.
- G1-D arm state/command API and joint numbering; BrainCo SDK/firmware and
  tactile packet fields.
- Timestamp/control rates, calibrated tool/camera transforms and watchdogs.
- Available phantom, independent force measurement and emergency stop.

The next code change should adapt a **read-only observation recorder** to those
actual interfaces. A placeholder SDK or invented joint map is not a deployment.
