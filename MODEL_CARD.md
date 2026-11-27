# Model card — simulation policies, not a medical device

## Scanning pair

The two checkpoints were selected by an existing independent paired evaluation,
not by taking the most recent training file:

- Tactile: `scan_feedback_20261109_155642_tactile/best_000001000000.zip`.
- No tactile: `scan_feedback_20261109_155642_no_tactile/best_000000780000.zip`.
- Evidence: `tactile_feedback_comparison_20261110_131708_153073/report.json` in
  the original workspace. Full artifact identities are in `manifest.json`.

This is asymmetric PPO with separate actor and privileged critic. The exported
actor does not receive critic inputs or true tool contact force. However, its
18 task features still contain privileged geometry, so it is **not** a
sensor-complete hardware actor. There is no VecNormalize for either scan actor.

| Nominal simulation evaluation, 30 paired episodes | Tactile | No tactile |
|---|---:|---:|
| Task success fraction | 0.667 | 0.567 |
| Full-trajectory force MAE (N) | 0.1915 | 0.2053 |
| Moving-interval force MAE (N) | 0.1699 | 0.1422 |

Do not claim an improvement on every metric: the moving-interval error is worse
for tactile in this test. Only one training seed is represented. The paired
bootstrap interval for the task-success difference crosses zero. These results
do not establish a general or clinical safety benefit.

Initialization already completes a physical simulated grasp, transport and
privileged preload before policy evaluation. The actor is trained for
normal-force regulation during a prescribed tangential scan, not autonomous
vision, initial object pickup, anatomy recognition or scan-path generation.
The base and waist are fixed. Simulated tactile signals are five MuJoCo touch
scalars, not BrainCo taxels. The forearm is a rigid curved shape with compliant
contact parameters, not a validated human-tissue model.

## Grasp initializer archive

`probe_ppo_validation_v1/bc_ppo_pipeline/final_model.zip` is a BC warm-started
policy followed by 4096 PPO steps. Its paired `vecnormalize.pkl` and `pair.json`
are included together. Native SB3 loading requires the matching policy/schema;
the normalization cannot be omitted or borrowed from another checkpoint.

The original held-out report contains 20/20 simulated successes, but only one
accepted target and near-object/privileged initialization. Contact-force peaks
in that simulation are not suitable hardware command limits. This archive is
not a directly deployable real-hand grasp controller. No compiled scene is
included; the original scene and target bank remain separate dependencies.

## Export verification versus physical validation

Exported scanning actors are checked against deterministic SB3 predictions on
fixed synthetic test vectors and preserve action clipping. That demonstrates
software equivalence, not grasp stability, force performance or sim-to-real
transfer. The native weights retain their original SHA256s. The archived critic
and optimizer state are not needed for portable TorchScript inference.

There are no robot communication commands in the offline runner. Rate and
timestamp checks only help reject invalid logs; they are not an independent
safety controller. Hardware SDKs, calibrated tactile mapping, sensing/geometry
estimators, real motion control, independent force measurement and protection
systems must still be integrated and validated.

## Explicit exclusions

SonoGym dual-hand pickup/gel-squeeze animation, the GAN ultrasound renderer,
medical anatomy assets and the optional learned force observer are not used as
evidence for these trained policies. No complete autonomous gel-application
policy or real human scanning capability is claimed.
