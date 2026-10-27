# Wheel Loader Isaac Lab migration

This directory contains the wheel-loader migration from Gazebo to Isaac Lab. The original
fixed-operation task remains available, and the current main task drives a mobile loader into a
20-cube pile. The validated state task keeps cameras disabled; an independent, resource-bounded
RGB variant now provides the visual interface needed for later VLA/WAM work.

## Pinned runtime

- Ubuntu 22.04
- Python 3.12 virtual environment: `../IsaacLab/env_isaaclab`
- Isaac Sim 6.1.0.0
- Isaac Lab commit: `75e9c8ce12b27ecc5dc17a3de822e39cc6506d80`
- PyTorch 2.12.0

The Isaac environment is isolated from the ROS 2 Humble Python 3.10 environment. Do not
source ROS 2 and then install packages into the Isaac environment.

## Commands

From the repository root:

```bash
# Recreate the pinned environment if needed.
./isaaclab/scripts/setup_environment.sh

# Expand Xacro, validate URDF, and convert it to fixed-base USD.
./isaaclab/scripts/build_assets.sh

# Run one environment, no cameras, no GUI, and exit after one 2400-step cycle.
./isaaclab/run_headless.sh

# Evaluate the registered scoop-and-lift task with its deterministic baseline.
./isaaclab/run_scoop_task.sh

# Run the bounded state-only collect/validate/replay/train/deploy smoke loop.
./isaaclab/run_closed_loop_smoke.sh

# Validate the training/deployment/evaluation lifecycle without training or simulation.
./isaaclab/run_closed_loop_dry_run.sh

# Validate the expert, collect golden trajectories, validate them offline, and replay them.
# The default is a two-seed smoke and does not train a model.
./isaaclab/run_golden_quality_gate.sh

# After the formal 20-seed gate passes, fit the bounded CPU policy and evaluate it.
./isaaclab/run_golden_overfit.sh

# Record one headless 720p scripted-expert episode to ../pics/expert_episode.mp4.
./isaaclab/run_expert_video.sh

# Render the mobile-base, 20-large-cube scoop scene to ../pics/mobile_cube_scoop_scene.png.
./isaaclab/run_mobile_scene_render.sh

# Preconvert the mobile loader and shared payload cube once. The render/demo launchers
# also invoke this idempotent step automatically.
./isaaclab/scripts/build_mobile_assets.sh

# Run the scripted drive-in/curl/lift demo and record ../pics/mobile_scoop_expert.mp4.
./isaaclab/run_mobile_scoop_demo.sh

# Evaluate the registered mobile task on three isolated seeds, headless and without cameras.
./isaaclab/run_mobile_scoop_task.sh

# Exercise the independent RGB task for 10 simulated seconds with one headless camera.
# This validates the interface and expert rollout; it does not collect or train.
./isaaclab/run_mobile_vision_smoke.sh

# Create the isolated CPU-only LeRobot 0.4.3 conversion environment.
./isaaclab/scripts/setup_lerobot_environment.sh

# Collect, convert, reload, and validate exactly one successful LeRobot v3 episode.
# Isaac and the CPU-only converter run sequentially; no training or Hub upload occurs.
./isaaclab/run_lerobot_episode_smoke.sh

# Run the corresponding one-episode V4.1 hopper RGB/4-D action smoke.
# This remains one environment and one camera, and never starts training.
./isaaclab/run_hopper_lerobot_episode_smoke.sh

# Run the three-episode V4.1 randomization canary, replay every episode, then
# convert and validate one aggregate LeRobot v3 dataset. No training is started.
./isaaclab/run_hopper_lerobot_canary_gate.sh

# Run the formal 30-episode visual-domain gate with a fixed 24/3/3 split.
# Collection/replay remain sequential and training and Hub upload stay disabled.
./isaaclab/run_hopper_lerobot_formal_gate.sh

# Probe target-conditioned behavior at five hopper positions with one RGB episode each.
# This collects lossless staging only; it does not convert, replay, upload, or train.
./isaaclab/run_hopper_geometry_visual_probe.sh
```

The smoke-test report is written to `isaaclab/logs/headless_smoke.json`. Override the
finite run length with `ISAAC_STEPS=3600`. Keep `num_envs=1` and cameras disabled until a
single-environment benchmark is stable. The launcher refuses to start below 12 GiB of free
VRAM or 16 GiB of available system RAM. While Isaac Sim is running, a watchdog terminates it
if total GPU memory use exceeds 22 GiB or available system RAM falls below 4 GiB.

The validated 2400-step run completed the full 20-second scripted cycle at about 341
simulation steps/s. Peak total GPU memory use was 4036 MiB, peak process RSS was 3.33 GiB,
and minimum available system memory was 28 GiB. Final boom and bucket tracking errors were
0.024944 rad and 0.005856 rad, respectively.

## Current scope

- The wheel-loader chassis and wheels are held at zero position.
- Only the boom and bucket execute a conservative scripted cycle.
- The bucket uses an open compound collision shape, so rigid objects can enter it.
- The registered fixed-base task validates scoop, curl, lift, success termination, metrics,
  golden trajectory recording, and deterministic replay.
- The current golden dataset and state-policy lifecycle remain state-only. The independent RGB
  task exposes images and sensor metadata, but no image dataset is collected by default.
- Large-scale collection and training remain disabled until the 20-seed formal quality gate passes.

The mobile-scoop scene loads a
floating-base wheel-loader asset with velocity-controlled wheel joints and places 20 rigid cubes,
each 0.50 m wide, in a three-level ground pile ahead of the lowered bucket. The resource-guarded
render command uses one environment and one RGB camera; it does not collect data or train a model.
The loader and cube URDFs are converted into a content-addressed directory under
`isaaclab/assets/generated/mobile_scoop/`; every cube references the same preconverted USD.
Repeated launches therefore reuse one asset version rather than creating one conversion cache per
cube. Generated USDs, logs, datasets, checkpoints, model artifacts, runs, and videos are ignored by
Git; their source URDFs, configurations, task code, scripts, documentation, and tests are tracked.

## Formal task

`Isaac-WheelLoader-Fixed-Scoop-Direct-v0` is registered under
`isaaclab/wheel_loader_task`. It provides a 2-D action space, 28-D state observation,
reset randomization, shaped rewards, explicit success/termination criteria, episode metrics,
and a deterministic expert baseline. See `isaaclab/wheel_loader_task/README.md` for the complete
contract. This first fixed-base task starts with material at the bucket mouth; acquiring material
from a ground pile requires base motion or a stationary feeding fixture.

`Isaac-WheelLoader-Mobile-Scoop-Direct-v0` is the formal ground-pile acquisition task. Its 3-D
action controls wheel velocity, boom position, and bucket position; its 155-D state observation
contains vehicle, bucket, and all 20 cube states. Success requires retaining at least one cube at
or above `1.50 m` for `0.40 s`. The reset currently applies only `+-5 mm` longitudinal pile jitter;
wider lateral and physical domain randomization remain a later robustness gate. The state-feedback
expert uses measured base position, bucket closure, containment, and lift state to change phases.

`Isaac-WheelLoader-Mobile-Scoop-RGB-Direct-v0` preserves that action, reward, reset, success, and
expert logic while changing the policy observation to a dictionary with `state: [155]` float32 and
`rgb: [240, 320, 3]` uint8. Its single cab-front camera is attached to `base_link`, runs at 15 Hz
under the 30 Hz control loop, and publishes frame number, monotonic simulation timestamp, intrinsic
matrix, and world pose in `extras["sensor_metadata"]["policy_camera"]`. Depth and segmentation are
off. The source-controlled camera contract is in
`isaaclab/wheel_loader_task/vision_contract.py`.

The independent V2 IDs `Isaac-WheelLoader-Gravity-Feed-Scoop-Direct-v0` and
`Isaac-WheelLoader-Gravity-Feed-Scoop-RGB-Direct-v0` replace the flat pile with a 10.5-degree
gravity feeder and shallow pickup pocket. Their expert checks feed availability and bucket load,
then performs one reverse-and-retry branch when the first scoop is empty. The state task retains
the 155-D diagnostic interface; the RGB actor receives only one 320x240 image plus 19-D robot
proprioception, with object truth and previous actions excluded. Resource-guarded scene, task,
vision, and video launchers use one environment and at most one camera.

The minimal V3 ID `Isaac-WheelLoader-Gravity-Feed-Dump-Direct-v0` adds an explicit
material destination without adding route planning. After the validated V2 scoop and lift, the
loader reverses in a straight line and unloads onto a flush blue receiving pad behind the loading
bay. Steering stays locked, the action remains 3-D, and success requires at least two cubes to be
stationary inside the destination for 0.60 seconds. Run its single-environment, camera-free smoke
with `isaaclab/run_gravity_feed_dump_task.sh`. Render the completed delivery state with the
single-camera headless launcher `isaaclab/run_gravity_feed_dump_render.sh`.

The validated seed-42 V3 smoke completed the full cycle in 721 control steps (24.03 simulated
seconds): three cubes were lifted, two were delivered and held in the receiving zone, and one
off-target cube was reported as spill. The run remained camera-free and peaked at 3806 MiB total
GPU memory.

The V4 ID `Isaac-WheelLoader-Gravity-Feed-Hopper-Direct-v0` replaces the flush pad with a fixed,
colliding 5.0 x 3.4 m low-sided receiving hopper in a separate yard lane. The action expands to
four values—wheel velocity, articulation steering, boom position, and bucket position—and the
baseline executes a bounded reverse-left/forward-right V turn before unloading. Hopper walls and
floor participate in physics; a separate chassis/wheel safety envelope terminates the episode if
clearance falls below 0.30 m. Success requires two released cubes below the wall top to remain
inside the hopper at low speed for 0.60 s. Run the camera-free smoke with
`isaaclab/run_hopper_task.sh` and generate the
single-camera presentation image with `isaaclab/run_hopper_render.sh`.

The validated seed-42 V4 smoke succeeded in 1159 control steps (38.63 simulated seconds): three
cubes reached the hopper volume, two satisfied the stable-delivery criterion, no spill occurred,
and minimum chassis-to-hopper clearance was 2.30 m. The camera-free run peaked at 3700 MiB total
GPU use; the 1280x720 headless render peaked at 5619 MiB, both below the 18 GiB watchdog.

### V4.1 appearance-only loader shell

The V4.1 loader keeps every collision shape, inertial entry, joint name, joint origin, and joint
limit from V4. Its Xacro visuals now use a layered front/rear body, framed smoked-glass cab, rear
engine cover and counterweight, paired lift arms, coarse tire tread and wheel hubs, hydraulic
barrels/rods, and a reinforced steel bucket. The implementation remains primitive-only: there are
no external meshes or textures to inflate startup time or GPU memory.

The expanded mobile URDF contains 127 visual elements while preserving the same 18-link physical
contract and all 17 joints. Content-addressed conversion records it as mobile asset digest
`765eec30f44448ec`. The seed-42 camera-free V4 task remained successful in 1133 steps with two
stable deliveries and 2.301 m minimum hopper clearance, peaking at 3953 MiB total GPU use. The
1280x720 one-camera headless render peaked at 6318 MiB and is saved as
`../../pics/wheel_loader_v4_1.png`. Because the robot pixels changed, image datasets created before
V4.1 should retain their original asset digest rather than being mixed without provenance.

The resource-safe mobile evaluator launches seeds 42, 43, and 44 as isolated sequential processes
because repeated in-process reset currently closes this Isaac runtime. Each process still uses one
environment, no cameras, and the same GPU/RAM watchdog. The validated smoke passed 3/3 episodes in
195-196 control steps, retained and lifted 1-2 cubes, used 3.637 GiB peak process RSS, and stayed
below 3.7 GiB total GPU use. Its aggregate report is
`isaaclab/logs/mobile_task/smoke.json`.

The bounded RGB smoke uses one environment and one camera in headless mode. Its validated 300-step
run covered 10 simulated seconds, preserved one expert success, produced 138 distinct camera frames,
and used 5564 MiB peak total GPU memory without triggering the 18 GiB watchdog. The report and two
small preview frames are written under `isaaclab/logs/mobile_vision/` and remain ignored by Git.

## LeRobot single-episode bridge

The visual task has a versioned LeRobot v3 bridge under `isaaclab/lerobot_bridge`. It records a
simulator-neutral staging episode first, closes Isaac Sim, then converts the episode with the
separate CPU-only `../env_lerobot` environment pinned to LeRobot 0.4.3. The actor-facing input is
one 240x320 RGB frame plus a 22-D deployable proprioceptive vector. The original 155-D simulator
state is retained as `sim.privileged_state` for QA and is explicitly excluded from training inputs.

The dataset runs at 15 Hz under the 30 Hz control loop. The expert selects one action per new camera
frame and holds it for two control ticks, so image, state, and action rows share one fixed sampling
clock. A camera-free deterministic replay must reproduce the success and remain within the stored
state/reward tolerance. The one-episode smoke writes ignored artifacts under `isaaclab/data/lerobot*` and reports
under `isaaclab/logs/lerobot_smoke/`. It does not train, upload, or collect multiple episodes.

The validated seed-42 smoke contains one successful 123-frame episode covering 245 control steps.
It retained and lifted three cubes, decoded all 123 H.264 frames, and reproduced the action sequence
with zero measured state error and `2.98e-8` maximum interval-reward error. Collection peaked at
5383 MiB total GPU use and 6.878 GiB process RSS; no OOM guard fired. The final LeRobot dataset is
about 494 kB, while lossless staging frames occupy about 6.1 MB.

### V4.1 hopper RGB/LeRobot bridge

`Isaac-WheelLoader-Gravity-Feed-Hopper-RGB-Direct-v0` is the visual data-collection form of the
V4.1 task. Its normalized action is fixed as `[wheel velocity, articulation steering, boom
position, bucket position]`; the corresponding physical target ranges are `[-1.05, 1.05] rad/s`,
`[-0.48, 0.48] rad`, `[-0.17, 0.45] rad`, and `[-0.45, 0.75] rad`. The actor receives one
320x240 RGB image and a 23-D robot-only proprioceptive vector containing base linear/angular
velocity, forward direction, four wheel velocities, steering/boom/bucket position and velocity,
and the previous 4-D action. The complete 156-D diagnostic state is stored only as privileged QA
metadata and is excluded from the declared training inputs.

The bridge samples at 15 Hz under the 30 Hz controller and holds every expert action for two
control steps. `run_hopper_lerobot_episode_smoke.sh` performs one headless collection, a separate
camera-free deterministic replay, CPU-only LeRobot 0.4.3 conversion, video decoding, and column
round-trip validation. Collection and replay run sequentially under an 18 GiB total-GPU watchdog;
conversion sees no CUDA device. The command never starts training, uploads data, or launches a
multi-episode job.

The validated seed-42 episode contains 572 RGB/action rows over 1144 control steps (38.13 simulated
seconds), delivers two cubes, and keeps 2.273 m minimum chassis-to-hopper clearance. Replay produced
zero state error and `4.77e-7` maximum interval-reward error. The final LeRobot dataset is about
1.8 MB, lossless staging is about 37 MB, peak total GPU use was 5886 MiB, and minimum available
system memory remained 24.592 GiB. Artifacts are under
`isaaclab/data/lerobot/wheel_loader_hopper_rgb_v2`, staging under
`isaaclab/data/lerobot_staging/hopper_v2_seed_42`, and the summary under
`isaaclab/logs/hopper_lerobot_smoke/summary.json`.

### V4.1 randomized collection canary

The first controlled randomization profile is versioned as `hopper_canary_v1`. It perturbs pile
position and layer offsets, initial boom/bucket position, and two light intensities while keeping
the hopper, camera calibration, physics, robot root pose, expert logic, and action ranges fixed.
The generated plan records every sampled value and its hash before collection. One full opposite
boundary corner was rejected after the expert did not finish within 1350 control steps; the plan
records that probe and replaces it with an opposite half-amplitude sample rather than silently
expanding the accepted operating region.

`run_hopper_lerobot_canary_gate.sh` runs the three accepted episodes as isolated sequential Isaac
processes, followed by camera-free replay. Only after Isaac exits does the CPU-only LeRobot process
build and reload the aggregate dataset. Resume is allowed only when the episode specification,
randomization profile, collection manifest, and replay hashes still match. Each Isaac process uses
one environment, one 320x240 RGB camera at 15 Hz, and the 18 GiB GPU/RAM watchdog.

The validated canary passed 3/3 episodes and contains 1667 synchronized RGB/proprioception/action
rows (`541`, `559`, and `567`). All episodes delivered two cubes; the minimum chassis-to-hopper
clearance was 2.281 m. The three randomization specifications, action trajectories, and RGB frame
trees are all distinct. Camera-free replay produced zero observation error and at most `5.96e-7`
interval-reward error. Peak total GPU use was 5692 MiB and minimum available system memory was
24.988 GiB. Lossless staging occupies about 101 MB and the final LeRobot v3 dataset about 4.9 MB.

The plan is under `isaaclab/data/lerobot_plans/hopper_canary_v1_3/`, staging under
`isaaclab/data/lerobot_staging/hopper_canary_v1_3/`, the aggregate dataset under
`isaaclab/data/lerobot/wheel_loader_hopper_rgb_canary_v1/`, and the reports under
`isaaclab/logs/hopper_lerobot_canary_v1/`. This is a stability canary, not the formal 30-episode
gate: it performs no training, upload, or release promotion.

### Formal 30-episode visual-domain gate

`run_hopper_lerobot_formal_gate.sh` freezes a deterministic 30-episode plan before collection and
assigns 24 train, 3 validation, and 3 test episodes. The accepted `hopper_formal_v3` profile uses
stratified dome- and key-light scales in `[0.9, 1.1]`. Pile pose, cube layout, initial joints,
camera calibration, physics, robot pose, action ranges, and expert logic remain fixed. Earlier
bounded probes showed that pile and initial-joint perturbations can break the current feeder/expert
interaction, so physical randomization is explicitly deferred rather than mixed into this release.

The validated run passed 30/30 collection and camera-free replay episodes, producing 16,230 rows
at 15 Hz (`541` per episode). Every episode delivered two cubes and kept at least 2.306 m
chassis-to-hopper clearance. Replay had zero maximum observation error and `3.88e-7` maximum
interval-reward error. All 30 randomization specifications and RGB frame trees are distinct; the
fixed expert produces one action trajectory by design. The actor contract remains one 320x240 RGB
image plus 23-D proprioception to a 4-D action, while the 156-D privileged state stays excluded
from training inputs.

Peak total GPU use was 5713 MiB and minimum available system memory was 25.204 GiB. Sequential
lossless staging occupies about 946 MiB and the final LeRobot v3 dataset about 44 MiB. The run did
not start training or upload to the Hub. The frozen plan is under
`isaaclab/data/lerobot_plans/hopper_formal_v3_30/`, staging under
`isaaclab/data/lerobot_staging/hopper_formal_v3_30/`, the dataset under
`isaaclab/data/lerobot/wheel_loader_hopper_rgb_formal_v3_30/`, and reports under
`isaaclab/logs/hopper_lerobot_formal_v3_30/`.

### Target-position randomization gate

Target geometry randomization moves the hopper collision bodies, visuals, task success and safety
volumes, lane markers, and expert target together. The camera-free mechanical canary passed 15/15
episodes over five positions with three seeds each: nominal, x offsets of `-0.30` and `+0.30` m,
and y offsets of `-0.25` and `+0.25` m. It produced five distinct expert action trajectories,
delivered at least two cubes in every episode, kept at least 1.871 m chassis clearance, and peaked
at 3641 MiB total GPU use.

The 15 Hz held-action RGB collector exposed a narrower positive-x limit: `+0.30` m allowed two
cubes to enter the hopper but only one became a stable delivery, while `+0.15` m passed. The
versioned `hopper_geometry_collection_v1` envelope is therefore x in `[-0.30, +0.15]` m and y in
`[-0.25, +0.25]` m. The rejected boundary remains recorded in the profile provenance.

`run_hopper_geometry_visual_probe.sh` passed 5/5 sequential one-camera episodes across the accepted
positions. The probe contains 2831 RGB/proprioception/action rows (`541`, `561`, `565`, `575`, and
`589`), five distinct action trajectories, and five distinct RGB frame trees. Every episode
delivered two cubes; minimum chassis clearance was 1.941 m, peak total GPU use was 5459 MiB, and
minimum available system memory was 24.107 GiB. No conversion, replay, upload, or training ran.
The plan is under `isaaclab/data/lerobot_plans/hopper_geometry_visual_v1_5/`, lossless staging under
`isaaclab/data/lerobot_staging/hopper_geometry_visual_probe_v1_5/`, and the summary under
`isaaclab/logs/hopper_geometry_visual_probe_v1_5/summary.json`.

## Minimal closed loop

The bounded smoke pipeline under `isaaclab/closed_loop` collects two expert episodes, validates and
replays them, fits a tiny CPU-only behavior-cloning model, and deploys it for three unseen-seed
episodes. Its offline dry-run only prepares and verifies lifecycle records; it executes no training
or simulation. Neither path enables cameras or large-scale processing. See
`isaaclab/closed_loop/README.md` and `isaaclab/closed_loop/SCHEMA.md` for the artifact contract.

## Golden trajectory quality gate

`run_golden_quality_gate.sh` is the pre-scaling gate. It runs one headless environment at a time,
with cameras disabled and the GPU/RAM watchdog enabled. The default `GOLDEN_EPISODES=2` only checks
the mechanics of expert validation, collection, offline validation, and deterministic replay. It
records `formal_gate_passed=false` and never starts training.

After the two-seed smoke is stable, run the formal 20-seed gate explicitly:

```bash
GOLDEN_EPISODES=20 GOLDEN_SEED_START=4200 ./isaaclab/run_golden_quality_gate.sh
```

The formal gate requires at least 90% expert success, 20 successful trajectories, exact task and
dataset hashes, and replay error at or below `1e-3`. Its report is written to
`isaaclab/logs/golden_quality/formal/summary.json`.

The validated formal run contains 20/20 successful episodes and 1,640 transitions. All recorded
observations, joints, bucket states, and object states replayed with zero measured error. The formal
dataset is `isaaclab/data/golden_expert.hdf5`.

`run_golden_overfit.sh` refuses to fit until that formal report and dataset hash match. It performs
one CPU closed-form ridge solve, checks train/holdout RMSE, verifies model/data/task-contract hashes,
then deploys on locked seeds 9001-9003 and applies the evaluation gates. It does not load a large
model or promote the resulting release candidate.
