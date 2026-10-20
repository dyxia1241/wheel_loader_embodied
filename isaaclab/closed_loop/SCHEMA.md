# Wheel-loader dataset schema v1

The smoke dataset uses Isaac Lab's HDF5 layout: episodes live under `data/demo_N`, the root
`format_version` is `1`, and task metadata is stored in `data.attrs["env_args"]`.

Each episode has `seed`, `success`, and `num_samples` attributes and these time-aligned arrays:

| Key | Shape | Meaning |
| --- | --- | --- |
| `obs/policy` | `[T, 28]` | Observation before applying the action |
| `next_obs/policy` | `[T, 28]` | Observation after the action, including terminal observation |
| `actions` | `[T, 2]` | Normalized boom and bucket commands |
| `rewards` | `[T]` | Environment reward |
| `terminated` | `[T]` | Task termination flag |
| `truncated` | `[T]` | Time-limit flag |
| `time` | `[T]` | Control timestamp in seconds |
| `states/joint_pos` | `[T, 7]` | Full articulation joint positions |
| `states/joint_vel` | `[T, 7]` | Full articulation joint velocities |
| `states/object_pos` | `[T, 2, 3]` | Block and sphere world positions |
| `task/success` | `[T]` | Latched success flag |
| `task/contained_fraction` | `[T]` | Fraction of objects inside the bucket |
| `task/mean_object_height` | `[T]` | Mean object-center height |

The last transition must be terminated or truncated. Dataset splits must be made by complete
episode, never by individual frames. The current smoke data contains no images.

The mobile RGB task remains separate from this state-only HDF5 schema. Its live observation and
synchronization contract is `wheel_loader_policy_camera_v1`; the LeRobot bridge below stores RGB,
camera frame number, simulation timestamp, intrinsics, and camera pose together.

## LeRobot visual dataset contract

`wheel_loader_lerobot_contract_v1` is the first visual/VLA dataset boundary. It targets LeRobot
Dataset v3.0 at 15 FPS and stores RGB as video plus low-dimensional Parquet features. Its formal
model inputs are only `observation.images.policy_camera` and the 22-D `observation.state`; the
155-D cube-aware state is stored as `sim.privileged_state` and must not be selected by training.

Collection first writes `wheel_loader_lerobot_staging_v1`, including exact simulator timestamps,
camera frame indices, two-tick action holds, camera calibration/pose, task metrics, task/camera/asset
hashes, and one PNG per sample. Only a successful episode may be converted. Conversion happens
after Isaac exits, in a separate CPU-only LeRobot 0.4.3 environment, and produces Parquet, MP4, and
metadata through the public `create/add_frame/save_episode/finalize` API. The validation gate reloads
the resulting dataset, compares every low-dimensional value with staging, decodes the MP4, and
checks that no training or Hub upload occurred. A separate camera-free replay applies each stored
action for its recorded two-tick hold and must reproduce success with state and reward error at or
below `1e-3`.

The policy manifest binds the model, source dataset, task ID, observation/action dimensions, control
period, safe fallback action, inference timeout, and maximum per-step action change with SHA-256
digests. Deployment rejects any mismatch before sending an action to the simulator.

Evaluation failures are written to `wheel_loader_hard_case_queue_v1`. Every item records the seed,
termination reason, return, object-height/containment metrics, and action-smoothness metrics so a
later collector can reproduce the case exactly.

## Golden dataset schema

The pre-scaling dataset uses schema `wheel_loader_golden_dataset_v1`. It retains the policy arrays
from v1 and adds the state required to diagnose or replay every transition:

| Key | Shape | Meaning |
| --- | --- | --- |
| `states/bucket_pos` | `[T, 3]` | Bucket world position |
| `states/bucket_quat_wxyz` | `[T, 4]` | Bucket world orientation in WXYZ order |
| `states/object_vel` | `[T, 2, 3]` | Block and sphere linear velocities |
| `task/state_valid` | `[T]` | Finite-state validity flag |
| `task/out_of_bounds` | `[T]` | Task-bounds violation flag |
| `task/peak_mean_object_height` | `[T]` | Latched peak mean object height |

Every golden episode must be successful, end exactly once, contain no invalid/out-of-bounds state,
and satisfy `next_obs[t] == obs[t+1]` within `2e-5`. Seeds are unique and ordered. The dataset stores
the full `wheel_loader_task_contract_v1` plus its SHA-256 digest. Deterministic replay refuses to run
if the current USD, timing, action mapping, reset randomization, initial state, or success thresholds
differ from the recorded contract.

The quality-gate reports are:

| Schema | Producer | Guarantee |
| --- | --- | --- |
| `wheel_loader_expert_validation_v1` | `validate_scripted_expert.py` | Explicit seed results and expert success gate |
| `wheel_loader_golden_collection_v1` | `collect_golden_dataset.py` | Successful-only, validated-seed collection |
| `wheel_loader_golden_dataset_validation_v1` | `validate_golden_dataset.py` | Offline shape, finite-value, timing, hash and boundary checks |
| `wheel_loader_golden_replay_v1` | `replay_golden_dataset.py` | All selected episodes reproduce within tolerance |
| `wheel_loader_golden_quality_gate_summary_v1` | `summarize_golden_quality_gate.py` | One task/dataset/contract binding and scale-readiness verdict |
| `wheel_loader_bc_fit_validation_v1` | `validate_bc_fit.py` | CPU fit method, integrity and RMSE gates |
| `wheel_loader_golden_overfit_summary_v1` | `summarize_golden_overfit.py` | Formal data, fit, deployment, evaluation and candidate share one hash chain |

Golden policy manifests include `task_contract_sha256`. Preflight verifies that value against the
dataset metadata; simulator deployment independently rebuilds the current task contract and rejects
any mismatch. Evaluation and candidate records carry the same digest, providing one chain across
data, fit, deployment, and evaluation.

## Lifecycle records

The higher-level lifecycle uses small JSON records. Every configuration and produced policy is bound
by a canonical configuration digest or an artifact SHA-256 digest.

| Schema | Producer | Guarantee |
| --- | --- | --- |
| `wheel_loader_training_config_v1` | Human-reviewed config | Dataset/model/split/resource limits and disabled-by-default execution |
| `wheel_loader_training_plan_v1` | `plan_training_run.py` | Deterministic episode splits, dataset hash, zero optimizer steps |
| `wheel_loader_deployment_config_v1` | Human-reviewed config | Task, dimensions, timing, headless runtime, safety and resource limits |
| `wheel_loader_deployment_preflight_v1` | `preflight_policy_deployment.py` | Dataset/model hashes match; no simulator or action was started |
| `wheel_loader_evaluation_config_v1` | Human-reviewed config | Locked seeds and explicit metric/failure thresholds |
| `wheel_loader_evaluation_report_v1` | `evaluate_policy_report.py` | Policy-bound metrics, Wilson interval and per-gate verdicts |
| `wheel_loader_release_candidate_v1` | `register_release_candidate.py` | Passed preflight/evaluation bound to one policy; not deployed |

Training, validation, and test membership is always by complete episode. Evaluation seeds are kept
outside the dataset split and must match the locked seed suite exactly. A release candidate is not a
production approval; promotion remains a separate explicit operation.
