# Wheel-loader scoop-and-lift tasks

## Fixed-base task

Gym ID: `Isaac-WheelLoader-Fixed-Scoop-Direct-v0`

This is an Isaac Lab `DirectRLEnv` task for the first fixed-position manipulation
milestone. The chassis, steering articulation, and wheels are held fixed. A policy controls
only the boom and bucket and must retain one cuboid and one sphere while lifting both objects.

Because the base cannot drive the cutting edge into a pile, reset places the two objects on the
rear half of the lowered bucket floor. This represents the state immediately after a stationary
approach. Ground-pile acquisition needs either base motion or a redesigned stationary feeding
fixture and is not counted as solved by this task.

## Interface

- Physics rate: 120 Hz
- Control rate: 30 Hz (`decimation=4`)
- Episode limit: 16 s / 480 control steps
- Action space: two continuous values in `[-1, 1]`
  - action 0 maps to boom target `[-0.16, 0.72]` rad
  - action 1 maps to bucket target `[-0.85, 0.55]` rad
- Observation space: 28 state values
  - normalized controlled joint position: 2
  - normalized controlled joint velocity: 2
  - previous action: 2
  - bucket position in the environment: 3
  - bucket forward and up axes: 6
  - two object positions in the bucket frame: 6
  - two object linear velocities: 6
  - normalized episode progress: 1

No image observations are enabled in this resource-safe version. Camera observations can be
added later without changing the action, reset, reward, or evaluation contract.

## Objective and termination

An object is considered contained when its center lies inside the configured open bucket volume.
An episode succeeds when both objects are contained, both centers are at least `0.90 m` high, and
that condition remains true for `0.40 s`. Success terminates the episode. Invalid numerical state,
objects leaving the task bounds, and the episode time limit also terminate or truncate it.

The dense reward combines object-to-bucket proximity, containment, and lift progress. Action-rate
and controlled-joint velocity penalties regularize motion. A one-time terminal bonus is issued on
success. Every reset restores the robot and both objects, adds up to `2.5 cm` XY object jitter, and
clears all episode metrics.

Reported metrics include success, containment fraction, mean and peak object height, hold time,
episode return, terminal object positions, and terminal bucket-frame positions.

## Resource-safe evaluation

From the repository root:

```bash
./isaaclab/run_scoop_task.sh
```

The runner defaults to one headless environment with cameras disabled. It refuses to start below
12 GiB free VRAM or 16 GiB available RAM, and its watchdog stops the process above 22 GiB total GPU
use or below 4 GiB available RAM. The JSON report is written to
`isaaclab/logs/scoop_task_eval.json`.

The deterministic baseline policy is exposed as `scripted_expert_action()`. It is intended for
task validation and initial trajectory collection, not as the final controller.

The validated single-environment baseline reached success in 82 control steps (2.73 simulated
seconds), with both object centers at about 1.10 m. A two-environment vectorized check also reached
2/2 successes. The two-environment run used about 3.54 GiB peak process RSS and 3.25 GiB peak total
GPU memory on the development machine.

To construct the task from another Python entry point, launch Isaac Sim first, add this directory
to `PYTHONPATH`, import `wheel_loader_task` to register the task, and call Gym:

```python
import gymnasium as gym
from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg

cfg = WheelLoaderScoopEnvCfg()
env = gym.make(TASK_ID, cfg=cfg)
observations, info = env.reset(seed=42)
```

## Mobile ground-pile task

Gym ID: `Isaac-WheelLoader-Mobile-Scoop-Direct-v0`

This `DirectRLEnv` task starts the free-base loader in front of the three-level pile of 20 large
cubes. It formalizes the complete drive-in, curl, retain, and lift sequence used by the mobile
demonstration.

- Physics/control rates: 120 Hz / 30 Hz
- Episode limit: 12 s / 360 control steps
- Action: 3 normalized values for wheel velocity, boom position, and bucket position
- Observation: 155 state values covering base pose/velocity/direction, wheel and implement joints,
  prior action, bucket pose axes, 20 cube positions in the bucket frame, 20 cube velocities, and
  episode progress
- Success: at least one cube remains inside the configured bucket volume at `z >= 1.50 m` for
  `0.40 s`
- Reset variation: the complete pile receives a seed-controlled longitudinal offset up to `5 mm`;
  lateral/domain randomization is deliberately deferred
- Policy baseline: `state_feedback_expert_action()` changes settle, approach, curl, lift, and hold
  phases from measured task state and applies per-action rate limits

Run the bounded evaluator from the repository root:

```bash
./isaaclab/run_mobile_scoop_task.sh
```

Seeds 42, 43, and 44 run in isolated sequential Isaac processes to avoid a repeated-reset shutdown
in the current runtime. At no point are multiple environments or cameras active. Override the small
seed set with `MOBILE_TASK_SEEDS="51 52 53"`; at most five seeds are accepted. The aggregate JSON is
written to `isaaclab/logs/mobile_task/smoke.json`.

The validated three-seed smoke passed 3/3 episodes in 195-196 steps. It lifted 1, 2, and 1 retained
cubes respectively, while peak process RSS was 3.637 GiB and peak total GPU memory stayed below
3.7 GiB. This establishes mechanics and interfaces; it is not a wide-randomization benchmark.

## Mobile RGB interface

Gym ID: `Isaac-WheelLoader-Mobile-Scoop-RGB-Direct-v0`

This is an independent visual variant of the mobile task. The state-only ID and its 155-D tensor
contract are unchanged. The RGB variant keeps the same 3-D action, dynamics, expert, reward, reset,
and success definitions, and returns:

- `observations["policy"]["state"]`: `[N, 155]` float32
- `observations["policy"]["rgb"]`: `[N, 240, 320, 3]` uint8 RGB
- `extras["sensor_metadata"]["policy_camera"]`: frame counter, monotonic simulation timestamp,
  `3x3` intrinsic matrix, world position, and XYZW world quaternion

The cab-front pinhole camera is rigidly attached to `base_link`. It renders at 15 Hz while control
runs at 30 Hz, so consecutive control observations deliberately hold the latest frame. The initial
profile is fixed to one camera and one environment; depth and segmentation are disabled. Its
versioned and hashed interface lives in `vision_contract.py`.

Run the bounded headless smoke from the repository root:

```bash
./isaaclab/run_mobile_vision_smoke.sh
```

The launcher requires at least 14 GiB free VRAM and 16 GiB available RAM, and stops the simulator
above 18 GiB total GPU use or below 4 GiB available RAM. It executes 300 control steps, validates
the image shape/type/rate/calibration/pose, requires one expert success, and writes only a JSON
report plus two preview PNGs under `isaaclab/logs/mobile_vision/`. It does not start collection,
training, or model inference.

For the single-episode LeRobot bridge, the 155-D state is split at collection time. Indices 3:25
form a 22-D deployable proprioceptive input: base linear/angular velocity, forward direction, four
wheel velocities, steering/boom/bucket position and velocity, and the previous three actions.
Absolute base position, bucket world truth, all cube positions/velocities, and episode progress are
not actor inputs. The entries preserve the task's existing normalization: linear velocity `/5`,
angular velocity `/3`, wheel velocity `/12`, normalized joint positions, joint-velocity divisors
`[1.0, 0.3, 0.4]`, and bounded previous actions. The state-feedback expert may still use simulator
truth as a demonstration teacher.

## Gravity-feed V2 task

Gym IDs:

- `Isaac-WheelLoader-Gravity-Feed-Scoop-Direct-v0`
- `Isaac-WheelLoader-Gravity-Feed-Scoop-RGB-Direct-v0`

V2 is independent of the original flat-pile task and does not change the existing 30-episode
dataset. Twenty 0.5 m cubes start on a 10.5-degree, low-friction rear ramp. They settle into a
shallow front pickup pocket bounded by side curbs and a bucket-safe 2 cm retention lip. Removing
the front row causes the rear rows to advance under gravity.

The robot interface remains 3-D: wheel velocity, boom target, and bucket target. The state task
keeps the 155-D diagnostic observation for backward compatibility. The RGB actor receives one
loader-mounted 320x240 camera at 15 Hz plus 19-D robot-only proprioception. Object coordinates,
absolute base position, episode progress, and previous actions are excluded from the actor input;
no depth, segmentation, or second camera is active.

The V2 privileged expert executes `feed_settle -> approach -> curl -> load_check`. If fewer than
two cubes are retained, it executes one `reverse_reset -> retry_approach -> retry_curl` branch,
then lifts. Success requires at least two retained cube centers above 1.50 m for 0.40 s. Reported
metrics add pickup/feed-zone occupancy, unique cubes flowed into the pocket, spill count, jam
duration, and expert retry count.

Run the bounded validation sequence from the repository root:

```bash
./isaaclab/run_gravity_feed_scene.sh
./isaaclab/run_gravity_feed_task.sh
./isaaclab/run_gravity_feed_vision_smoke.sh
```

The scene validation settles the payload, temporarily removes four front cubes, and requires at
least two replacements. The task smoke runs one headless expert episode. The vision smoke uses one
environment and one camera and saves two policy-view previews. All three launchers preflight free
VRAM and RAM and terminate above 18 GiB total GPU use or below 4 GiB available system RAM.

## Fixed-hopper V4 task

Gym ID: `Isaac-WheelLoader-Gravity-Feed-Hopper-Direct-v0`

V4 keeps the V2 gravity feeder and adds a separate fixed receiving hopper. The loader acquires and
lifts material, reverses clear with left articulation, executes a forward right-hand V turn, and
dumps over the hopper wall. The 4-D action is `[wheel velocity, articulation steering, boom
position, bucket position]`; the diagnostic state is 156-D because it retains the prior action.

The 5.0 x 3.4 m hopper has a colliding floor and four 0.9 m walls. Yellow ground lines mark the
standoff corridor. Success requires at least two released cubes inside the hopper and below its wall
top, moving no faster than 0.24 m/s, for 0.60 s. A task-level proxy around both chassis halves and
all four wheels enforces 0.30 m minimum clearance independently of the physical contacts. Any proxy
violation terminates the episode.

Run the one-environment headless smoke and presentation render from the repository root:

```bash
./isaaclab/run_hopper_task.sh
./isaaclab/run_hopper_render.sh
```

Both launchers are single-process and guarded at 18 GiB total GPU use. Seed 42 succeeds in 1159
control steps, delivers two cubes after three enter the receiver, reports no spill, and maintains
2.30 m minimum chassis/wheel clearance. No collection or training is started by either command.
