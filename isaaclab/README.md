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

# Record one headless 720p scripted-expert episode (archived at ../docs/pics/2026-10-08/2026-10-08_expert_episode.mp4).
./isaaclab/run_expert_video.sh

# Render the mobile-base, 20-large-cube scoop scene (archived at ../docs/pics/2026-10-08/2026-10-08_mobile_cube_scoop_scene.png).
./isaaclab/run_mobile_scene_render.sh

# Preconvert the mobile loader and shared payload cube once. The render/demo launchers
# also invoke this idempotent step automatically.
./isaaclab/scripts/build_mobile_assets.sh

# Run the scripted drive-in/curl/lift demo (archived at ../docs/pics/2026-10-08/2026-10-08_mobile_scoop_expert.mp4).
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
`../docs/pics/2026-11-05/2026-11-05_wheel_loader_v4_1.png`. Because the robot pixels changed, image datasets created before
V4.1 should retain their original asset digest rather than being mixed without provenance.

### V5 granular multi-cycle task (validated headless benchmark)

`Isaac-WheelLoader-Granular-MultiCycle-Direct-v0` introduces a compact-receiver study for
progress-conditioned repeated loading. The full scene contains 160 rounded 0.25 m particles at
3.5 kg each, preserving the V4 reference inventory of 560 kg and 2.5 m3 while increasing the
discrete count eightfold. A three-layer pickup bank and two-layer reserve feed the same physical
pile; particle state is never teleported between cycles. The compact receiver's measured
source-to-receiver distance is 8.99086 m, 25.194% shorter than the 12.01897 m V4 reference route,
while the formal run preserves 0.377 m minimum receiver clearance.

The action remains four-dimensional: wheel velocity, articulated steering, boom position, and
bucket position. The privileged expert records pile height, source count, approach/cut profile,
loaded/delivered/spilled mass, duration, approximate actuator energy, action integral/variation,
and dump retries for each requested cycle. Later cuts use a different approach depth and a bounded
physical retreat/re-entry loop when measured lifted load is insufficient. The third cut is
explicitly progress-conditioned: it penetrates 1.15 m into the evolved low face, waits for four
particles in the physical capture core, closes slowly around that measured load, and only then
executes the breakout lift. The fixed acceptance contracts are `(8, 4, 4)` lifted particles,
`(5, 2, 2)` delivered particles, and `(4, 2, 2)` maximum residual particles for the three cycles.

V4 and V5 robot assets are intentionally isolated. V4 continues to use the validated
`wheel_loader_mobile` digest `765eec30f44448ec`. Historical V5 replays and datasets are pinned
to `70b8127a81525f74`. The 2026-11-27 composed-USD audit found that this historical loader's
collision floor is **1.8 m wide**, while the current layout, controller corner probes and
some payload bounds assume a **2.8 m bucket**. A declared geometry field in an old report
does not establish the collider dimensions. Keep those outcomes as historical asset-specific
results; they do not validate the declared 2.8 m scene.

The current source asset `8ce373ccbdf456a3` has a measured 2.8 m floor and passes the new CPU
geometry check. It is experimental until fresh physical task checks pass. The terrain,
160-particle inventory and acceptance thresholds remain unchanged. The explicit entry below
checks composed colliders before starting Isaac and retains the existing memory watchdog:

```bash
GRANULAR_CANARY_MAX_STEPS=3600 \
  GRANULAR_CANARY_REPORT="$PWD/isaaclab/logs/granular_multicycle/current_geometry_probe/report.json" \
  ./isaaclab/run_granular_geometry_canary.sh --target-cycles 1 --allow-failure
```

`run_granular_multicycle_task.py` now records a composed geometry audit in each new report.
`--require-asset-geometry-match` rejects a mismatch. Historical replay commands below retain
their old pin explicitly for reproducibility. Single-scoop snapshots now bind the loader
asset digest; untagged old snapshots are treated as historical `70b8127a81525f74` and cannot
be restored under wider colliders. New-geometry experiments start from an initial reset.
The audit and measured width comparison are in `logs/granular_multicycle/asset_geometry_audit_v1/`.

The current-geometry expert entrypoint now defaults to `--entry-layout flared`. Only the two
short front curbs change: their front centre lines open to +/-2.20 m and their rear ends
join the unchanged apron walls at +/-1.82 m. Both curbs keep physical collision, thickness
and height; the sloped bed, feed walls, receiver and particle inventory are unchanged.
Use `--entry-layout legacy` to reproduce historical straight-corner reports.
The saved third-entry state previously stalled at blade x about 6.04 m with a 0.64 rad/s
wheel command and all software clearance multipliers equal to one. With the flared curbs
and the same controller, a single bounded probe advanced the chassis 1.218 m and reached
blade x=6.833 m at 0.470 m/s. All hard safety flags remained false. This verifies forward
entry only; it does not establish a third completed transfer or whole-pile success.
The result and frozen execution sources are under `logs/granular_multicycle/flared_entry_forward_v1/`.
`--forward-probe` stops during insertion once forward motion is verified, or fails before
curl/transport if insertion ends without that result.

`--crowd-during-curl` is an opt-in expert variant for the repaired entry. It keeps a
0.28 rad/s wheel command during the first 1.8 seconds of curl, cutting the command after
0.35 m of extra chassis travel and retaining the tire/floor guards. It adds no stage time.
One matched third-trip checkpoint comparison increased total new deliveries from 5 to 9
and certified deliveries from 3 to 7, with prior deposits preserved and no hard safety
violations. This is a single checkpoint comparison, not a validated success rate or fresh
three-trip run. The baseline remains available without the flag. Evidence is under
`logs/granular_multicycle/flared_entry_third_moving_curl_v1/comparison.json`.

### Supervised repeated whole-pile transfer

The opt-in `--transfer-apron` scene uses a 1.75 m, 2° working surface,
joined by a 10° transition to the 18° feeder. The entrance widens to 4.30 m
before joining the 3.80 m working bay. The original 2.8 m bucket and compact
receiver are retained. Reset places 96 particles on the apron and 64 on
the feeder, with no changes to the 160-particle inventory. The scene and
controller use the same surface profile. During preparation the expert
refreshes the material front so that slumping cannot leave it waiting at a
waypoint that has become obstructed.

Run just the first loading and retention check from reset:

```bash
./isaaclab/run_single_scoop_assay.sh current-geometry-expert \
  --transfer-apron --local-scoop-only --trace-forward-gates --max-seconds 60
```

The check stops after withdrawal and transport lift. It reports the settled
bank, entry and payload criteria. Delivery and cyclic return are measured in
separate full-task runs. Transfer-apron checkpoints require the same scene.
The first passing check is `logs/granular_multicycle/transfer_apron_local_smoke_v3/report.json`:
6 certified particles after withdrawal and lift, 29.37 simulated seconds,
with no hard safety flags. The fresh transfer-apron flow prepares the low
entry directly from the reset lane after settling the material.

`--steeper-transfer-apron` selects the 4°/14°/24° surfaces and uses their
local directional pitch as an insertion target with independent blade and
floor clearance feedback. `--fixed-source-return` runs the reusable return in
`wheel_loader_task/fixed_source_return.py`. It straightens in the clear yard,
backs up to create a fixed steering corridor, follows the bucket centre back
to the source lane, stops, and checks the measured chassis headings and whole
bucket envelope before the next cut.

Run the continuous two-trip acceptance check with:

```bash
./isaaclab/run_single_scoop_assay.sh current-geometry-expert \
  --steeper-transfer-apron --fixed-source-return --trace-forward-gates \
  --max-trips 2 --max-seconds 245
```

The fixed-seed run from reset completed both deliveries in 177.5 simulated
seconds. It left 13 particles stably delivered after trip one and added four
certified particles on trip two, for 17 stable deliveries. Its report is
`logs/granular_multicycle/transfer_apron_two_trip_fixed_return_v1/report.json`.
The first-trip clip is `../docs/pics/2026-12-03/2026-12-03_steeper_apron_first_transfer.mp4`.

`--gravity-funnel-apron` selects the easier heavy-material loading scene. The
3.10 m central channel follows a 0.7° entry and 1° loading deck, while the
surrounding side returns rise at 55° and the rear transition/feed surfaces rise
at 32°/42°. Each of the 160 particles is 5.25 kg, for an observed PhysX total
of 840 kg. The funnel expert raises its entry clearance and limits the first
cut to x=7.70 m to avoid overfilling the bucket.

```bash
./isaaclab/run_single_scoop_assay.sh current-geometry-expert \
  --gravity-funnel-apron --trace-forward-gates --max-trips 1 --max-seconds 125
```

The fixed-seed first transfer completed in 74.0 simulated seconds, with seven
stable heavy particles delivered, six certified IDs, no hard safety flag and a
3761 MiB peak GPU allocation. The report is
`logs/granular_multicycle/gravity_funnel_first_transfer_v4/report.json`.
The matching 2x playback clip is `../docs/pics/2026-12-03/2026-12-03_gravity_funnel_first_transfer.mp4`.

### Original apron reference

Run the reusable material-aware expert with one guarded command:

```bash
./isaaclab/run_supervised_material_transfer.sh
```

The command keeps seed 42, one environment, headless execution, no cameras and no
training. It writes to a new timestamped directory and refuses to overwrite an
existing report. Each round physically clears the lowering sweep, approaches
the material face with a low bucket, inserts toward the deepest supported
remaining material, curls while advancing, withdraws, lifts, transports,
unloads and returns. The return handoff checks the actual whole-bucket lateral
envelope and vehicle headings rather than requiring the changing pile centroid.

The current `geometry_limited_greedy_scoop_v8` variant has no default 9 m cut cap
or fixed 2.55 m chassis cap during the local scoop. Its endpoint follows the
rear material extent, bounded by the actual rear wall with 0.30 m clearance
(blade x=10.64 m in this scene). The tire/material lookahead, blade/floor
clearance guards, stalled-forward-motion detection, per-stage time budgets
and 0.35 m commanded curl advance remain active. An optional conservative
`--maximum-cut-x` can shorten the cut. Reaching the planned endpoint does not
certify a load: withdrawal, transport retention and receiver delivery still
use measured particle IDs and the existing thresholds.

The mission stops at a failed stage, any hard safety flag, 180 simulated seconds
without a new delivery, 24 completed rounds or 1800 simulated seconds. These
are bounded-run stops; full success still requires all 160 particles to settle
inside the receiver under the native safety/completion gates. It does not
remove scattered, perched or spilled particles to make the count pass.

Each output directory contains `progress.json`, `rounds.csv`, frozen sources,
`before_trip_N.pt` and `after_trip_N.pt` checkpoints. Resume a completed round
without recreating the material:

```bash
./isaaclab/run_supervised_material_transfer.sh \
  --checkpoint /absolute/path/to/checkpoints/after_trip_4.pt
```

Checkpoints restore exposed physical/controller state, not PhysX contact
warm-start caches. Segments are explicitly labeled as resumed; they do not
establish a fresh uninterrupted success. This expert is not yet an approved
dataset teacher profile and cannot silently enter the historical training set.

Combine completed segment reports in execution order with
`scripts/summarize_supervised_transfer.py REPORT... --output-dir OUTPUT`.
The consolidated evidence for this supervised development run is in
`logs/granular_multicycle/supervised_transfer_summary/`.
The supervised sequence currently completes four transfer rounds (27, 6, 10,
3 new particles; cumulative 46/160). The fifth attempt with fixed cut/root caps
removed reached blade x=8.995 m, maximum chassis x=1.934 m, but admitted no
qualified bucket load. It stopped before transport. Thus this program is a
reusable bounded diagnostic, not a completed whole-pile expert. Remaining
inventory, including scattered/perched particles, and the fifth-attempt
diagnosis are saved alongside the consolidated report.

Two opt-in fifth-scoop comparisons use the original `before_trip_5.pt`:
`--match-apron-pitch` brings the cutting plate closer to the original apron
grade. `--raised-pickup-apron` replaces the lower section with a 0.205 m high
flat deck and an entry bevel, keeping the rear feeder. The deck probe maps
undelivered particles in that footprint to the new support surface before
stepping physics. The report records each adjustment. Deck checkpoints require
the same deck layout when restored. Both comparisons reached the material,
displaced it forward, and stopped with no certified load. See
`logs/granular_multicycle/fifth_apron_pitch_probe_v1/report.json` and
`logs/granular_multicycle/fifth_raised_pickup_apron_v1/report.json`.

For the thin-wedge comparison, build the isolated USD on CPU with
`scripts/build_thin_wedge_probe_asset.py`, then pass its emitted digest through
`SINGLE_SCOOP_ASSET_DIGEST` and run the same checkpoint with
`--thin-wedge-probe --match-apron-pitch --max-trips 5`. The candidate preserves
the underside and uses a 2 cm tip tapering to the original 8 cm rear thickness.
It removes the front rib. The comparison retained one physically verified
particle after withdrawal, below the existing two-particle transport gate.
See `logs/granular_multicycle/fifth_thin_wedge_probe_v1/report.json`.

The first fresh 2.8 m task loop now passes with the opt-in feedback expert:
6 particles are withdrawal/transport certified and all 6 subsequently reach the receiver;
9 total particles are stable in the receiver after 87.667 simulated seconds. The first-trip
contract remains 6 loaded and 5 delivered. It uses a geometry-cleared lowering site, a separate
low approach to the material face, and distance-bounded insertion inside the existing
18-second local skill window. The earlier fixed 0.4 m retreat left the bucket supported on
the material at about 0.234 m blade clearance. Clearing the full rotating reach established
the entry pose; approaching the face avoids spending the insertion budget crossing empty yard.

```bash
SINGLE_SCOOP_REPORT="$PWD/isaaclab/logs/granular_multicycle/current_geometry_reproduction/report.json" \
  ./isaaclab/run_single_scoop_assay.sh current-geometry-expert \
  --max-trips 1 --max-seconds 180 --prepare-source-entry --clear-entry-path \
  --approach-material-face --match-required-load --distance-aware-cut
```

This verifies an expert-controlled bounded trip from reset, not whole-pile success or ACT
performance. `logs/granular_multicycle/current_geometry_distance_cut_v1/report.json` is the
physical result; its `analysis/entry_progress.png` compares four engineering probes with
exactly equal exposed starting physics. Each configuration has one probe, so the chart is
not a success-rate estimate. A fresh two-trip run is kept separately under
`logs/granular_multicycle/current_geometry_two_trips_v1/`; inspect its final report before
claiming continuous operation. All 160 particles must still settle in the receiver for
whole-pile success. Historical 1.8 m datasets and new 2.8 m task data must remain separate.

Run the guarded headless canary from the repository root:

```bash
GRANULAR_CANARY_PROFILE=80 GRANULAR_CANARY_MAX_STEPS=3600 \
  GRANULAR_CANARY_REPORT="$PWD/isaaclab/logs/granular_multicycle/canary_80_third_staged_curl.json" \
  ./isaaclab/run_granular_multicycle_canary.sh --target-cycles 1

GRANULAR_CANARY_PROFILE=160 GRANULAR_CANARY_MAX_STEPS=14400 \
  GRANULAR_CANARY_REPORT="$PWD/isaaclab/logs/granular_multicycle/formal_160_three_cycles.json" \
  ./isaaclab/run_granular_multicycle_canary.sh --target-cycles 3
```

Validate the simplified 80-particle single-cycle task across three seeds. The
episodes run as isolated processes in strict sequence and reuse the same GPU/RAM
watchdog; the batch never starts cameras or training:

```bash
GRANULAR_STABILITY_SEEDS="42 43 44" \
  ./isaaclab/run_granular_stability_batch.sh
```

The default aggregate report is
`isaaclab/logs/granular_multicycle/stability_80_42_43_44.json`; individual JSON
reports and console logs are stored in the adjacent `stability_80_42_43_44/`
directory. The batch passes only when every episode completes one cycle, meets
its delivery threshold, has zero out-of-bounds particles and no wheel-material
contact, and remains headless with training disabled.

The first validated stability batch passed seeds `42`, `43`, and `44` (`3/3`).
Loaded/delivered particle counts were `[6, 5, 4]` for both metrics, with zero
spill, zero out-of-bounds particles, and no wheel-material contact. Episodes
completed in 2441--2447 control steps; peak total GPU use was 3896 MiB, peak
process RSS was 3.722 GiB, and minimum available system memory was 31.914 GiB.

For the smallest multi-cycle feasibility check, run one fixed seed for two
cycles in the 160-particle scene. Pinning the validated V5 asset digest keeps
this check independent of later geometry experiments:

```bash
GRANULAR_ASSET_DIGEST_OVERRIDE=70b8127a81525f74 \
  GRANULAR_CANARY_PROFILE=160 GRANULAR_CANARY_SEED=42 \
  GRANULAR_CANARY_MAX_STEPS=11700 \
  GRANULAR_CANARY_REPORT="$PWD/isaaclab/logs/granular_multicycle/single_seed_multicycle_feasibility.json" \
  ./isaaclab/run_granular_multicycle_canary.sh --target-cycles 2
```

This profile requires `(6, 4)` lifted particles, `(5, 2)` delivered particles,
and at most `(4, 2)` residual particles across the two cycles. It does not
reset the loader, material pile, or receiver between cycles. The independent
three-cycle formal thresholds remain unchanged.

The validated fixed-seed run completed both cycles in 11081 control steps
(369.37 simulated seconds). Per-cycle lifted and delivered counts were both
`[6, 4]`, with spill counts `[0, 1]`, zero out-of-bounds particles, and no
wheel-material contact. It used one headless environment with cameras and
training disabled. Peak total GPU use was 3515 MiB, peak process RSS was
3.688 GiB, and minimum available system memory was 30.595 GiB. The evidence is
`isaaclab/logs/granular_multicycle/single_seed_multicycle_feasibility.json`.

To continue the optimized v37 sequence on the original 160-particle yard,
run the fixed-seed whole-pile diagnostic:

```bash
GRANULAR_CANARY_PROFILE=160 GRANULAR_CANARY_SEED=42 \
  ./isaaclab/run_granular_multicycle_canary.sh --continue-after-two --allow-failure
```

This runs one 480-s episode with no reset between trips. It keeps the v37
first-two-trip load and delivery gates, then uses the existing depleted-pile
expert. The separate continuation report records cumulative stable delivery,
trip and source times, and final coordinates and regions for undelivered
particles. A timeout preserves the measured result without passing the
whole-pile success criterion.

For the staged-retention comparison, add `--earlier-toe-insert --stage-later-load`.
From trip three onward, the expert latches a measured load, stops the chassis,
and curls at low height before lifting. The report is separate from the
baseline, and the second trip's action hash can be compared against v37.

The guarded small-load cleanup trial adds `--lift-before-curl --cleanup-scoops`
to that command. From trip three onward the preload trigger still requires
four particles, but a trip may continue with two verified lifted particles
and requires two stable deliveries. The report records these gates and the
maximum forward position during source actions. The earlier short crowd
experiment is isolated behind `--cleanup-crowd` for comparison.

Analyze how the scoop action changes as the pile evolves without launching
Isaac Sim, cameras, or training:

```bash
"$PWD/../IsaacLab/env_isaaclab/bin/python" \
  isaaclab/scripts/analyze_granular_multicycle_progress.py
```

The analysis aligns each cycle from the first source approach through the
verified lift, excluding transfer and unloading. In the validated episode, the
full-pile scoop took 41.17 s and one capture attempt. After the starting pile
height fell from 1.147 m to 0.817 m, the depleted-pile scoop took 219.60 s,
entered capture nine times, and entered reverse-retry 15 times. Retry phases
consumed 112.63 s, or 51.29% of the second source interaction. The generated
action trace, progress summary, and provenance-linked JSON are stored under
`isaaclab/logs/granular_multicycle/analysis/`. These outputs make the current
high-pile/low-pile behavior gap explicit before adding visual policies or finer
granular material.

The isolated seed-42 80-particle canary passed in 2192 control steps (73.07 simulated seconds):
three particles were physically lifted and all three were stably delivered, none left the task
bounds, minimum receiver clearance was 0.700 m, peak process RSS was 3.717 GiB, and peak total GPU
use was 3867 MiB.

The authoritative seed-42 160-particle run passed all three physical scoop-transfer-dump cycles in
12651 control steps (421.70 simulated seconds). Per-cycle lifted and delivered counts were both
`[8, 5, 4]`; spill counts were `[6, 0, 9]`; cycle durations were `[72.93, 101.63, 247.13]` s; and
the approximate actuator energies were `[920970, 740724, 2957264]` J. The evolving pile height and
source inventory are logged before and after every cycle, and the distinct penetration targets
`[0.078, 0.270, 0.872]` m plus distinct action integrals confirm that the expert does not replay one
fixed motion. The run delivered 17 particles total, reported zero out-of-bounds particles, peaked
at 3899 MiB total GPU use and 3.726 GiB process RSS, and used one headless environment with cameras
disabled and no training. The evidence reports are the two paths used in the commands above.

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

## Pile-dependent cut experiment

The `adapt-cut` assay compares the validated fixed 7.56 m blade endpoint with
an endpoint selected from the current low central bank. It uses the original
160-particle sloped scene and seed 42, starting from the saved pre-third-cut
checkpoint. Before each paired trial, source material is shifted along the
slope and settled for two seconds. Both arms restore the same particle and
vehicle state. Material evolves continuously during each rollout.

The selector changes the longitudinal endpoint. Steering logic, insertion
speed, blade clearance, curl profile, four-second transport lift, receiver
stand-off and safety limits are shared. The budget is 80 simulated seconds
for one scoop and transfer. Successful transfers hold their final pose for
the rest of that budget. Insufficient loads stop at the handoff, and a safety
termination is counted as a failed trial. The particle-ID report distinguishes
withdrawn load, transport-qualified load and material stably delivered.
Targets within half a nominal particle width (0.125 m) of the established
7.56 m endpoint retain that endpoint. This rule was added after the initial
probe exposed degradation from a four-centimeter adjustment at the nominal bank.

The selector reads privileged particle positions. Its paired results measure
whether pile geometry can improve control. Camera-based selection still needs
its own observation contract and deployment validation. PhysX contact caches
are outside the available checkpoint API, so paired restoration guarantees
equal observable initial state and can still produce solver variation.

```bash
# Create the fixed-seed checkpoints when they are absent.
./isaaclab/run_single_scoop_assay.sh capture

# Run the three source offsets sequentially in one headless environment.
SINGLE_SCOOP_REPORT="$PWD/isaaclab/logs/granular_multicycle/pile_cut_adaptation_seed42/report.json" \
  ./isaaclab/run_single_scoop_assay.sh adapt-cut
```

Use `--fixture-dir` and `--policy` to run each arm in a fresh Isaac process
against the saved fixture. Run policies sequentially under the resource guard.
The final comparison uses this process setup and matches the source fixture
hash for each pair. The retention metric follows the same eligible IDs after
withdrawal and allows a new co-motion dwell after supported bucket-local slip.
An ID that loses physical support remains excluded.

```bash
SINGLE_SCOOP_REPORT="$PWD/isaaclab/logs/granular_multicycle/cut_fixed/report.json" \
  ./isaaclab/run_single_scoop_assay.sh adapt-cut --source-shift 0.30 \
  --fixture-dir "$PWD/isaaclab/logs/granular_multicycle/pile_cut_adaptation_seed42" \
  --policy fixed
SINGLE_SCOOP_REPORT="$PWD/isaaclab/logs/granular_multicycle/cut_selected/report.json" \
  ./isaaclab/run_single_scoop_assay.sh adapt-cut --source-shift 0.30 \
  --fixture-dir "$PWD/isaaclab/logs/granular_multicycle/pile_cut_adaptation_seed42" \
  --policy pile_selected
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/analyze_pile_cut_comparison.py \
  isaaclab/logs/granular_multicycle/cut_fixed/report.json \
  --paired-report isaaclab/logs/granular_multicycle/cut_selected/report.json \
  --output-dir isaaclab/logs/granular_multicycle/cut_comparison
```

The final seed-42 development probe used source shifts of 0.00, 0.30 and
0.60 m. Fixed endpoints stably delivered `[2, 0, 0]` particles and the guarded
pile-selected endpoints delivered `[2, 4, 4]`, with zero safety terminations
in the six independent-process trials. The nominal action hash was identical
between the two policies. A second independent run at +0.30 m reproduced the
selected policy's full action hash and its four delivered particle IDs.
These are separate one-attempt probes of three designed source conditions.
The half-particle target rule was calibrated during this probe.

The merged report, source hashes, summary and comparison figure are under
`isaaclab/logs/granular_multicycle/pile_cut_adaptation_seed42_final/`.

The registered whole-pile task exposes the shared local expert through
`expert_pile_selected_cut=True`, together with the seam-roll trip flags. Both
the paired assay and the task call `PileScoopExpert`, including its 14-second
scoop, four-second transport lift and particle-ID handoff checks. Its +0.30 m
regression reproduced the full previous action hash. A continuous seed-42
run from the initial reset completed four trips with deliveries `[6, 4, 2, 3]`
and preserved every earlier deposit. Both later cuts selected the nominal
endpoint under the half-particle rule. The report is under
`isaaclab/logs/granular_multicycle/pile_selected_integration/`.

```bash
GRANULAR_CANARY_PROFILE=160 GRANULAR_CANARY_SEED=42 \
  ./isaaclab/run_granular_multicycle_canary.sh --continue-after-two \
  --earlier-toe-insert --stage-later-load --lift-before-curl --cleanup-scoops \
  --seam-roll-third-scoop --seam-roll-fourth-scoop --pile-selected-cut --allow-failure
```

### Granular RGB interface and one-recording smoke

`Isaac-WheelLoader-WholePileTransfer-RGB-Direct-v0` adds one 320x240 loader-mounted
camera. The actor sees RGB and the same 23-dimensional robot-only state prefix.
The 996-dimensional diagnostic vector remains a privileged QA field. Control,
camera and data rows use 30 Hz, retaining the verified expert control clock.
V5 bucket targets span `[-1.04, 1.30]` rad and have their own data contract.
Camera buffers are captured lazily when each control-step observation is read.
The sensor-clock boundary check starts at 512 seconds to exercise long-uptime
float32 scheduling. Collection checks frame and timestamp increments on every
row and reports a failed gate immediately if synchronization drifts.

The short camera check writes three previews and 180 diagnostic rows. The
recording smoke streams RGB directly into a video, records one rollout from
the initial reset through the fourth productive trip, runs a camera-free
replay, then converts and reloads one LeRobot v3 episode in `../env_lerobot`.
Its boundary is a recording truncation, and whole-pile success continues to
require all 160 particles. The four-trip milestone has a separate field.

```bash
SINGLE_SCOOP_REPORT="$PWD/isaaclab/logs/granular_rgb_camera_check/report.json" \
  ./isaaclab/run_single_scoop_assay.sh camera-smoke --sensor-clock-origin 512
./isaaclab/run_granular_rgb_episode_smoke.sh
```

The verified seed-42 recording is under `logs/granular_rgb_episode_smoke_v2/`.
It contains 11,726 synchronized rows at 30 Hz and four deliveries `[6, 4, 2, 3]`.
Camera-free replay reproduced all 996 diagnostic state values and supervisor
actions exactly. The CPU-converted LeRobot dataset occupies 68,375,720 bytes;
`full_column_validation.json` also checks all 15 numeric columns over every
row. The recording remains a four-trip truncation with whole-pile success
false. The failed `v1` recording is retained for diagnosis and must not be used
for training. The smoke launcher now chooses fresh timestamped output paths
by default, while explicit environment-variable paths remain supported.

### Continuous transfer and the first learned scoop

The overall objective remains physical transfer of the original 160 particles
into the receiver. A bounded experiment can stop after a trip budget, a rejected
certified scoop, or a delivery plateau; none of those boundaries passes the
whole-pile criterion. The repeat option reuses the same pile-selected local
controller on every trip from the third onward and preserves the existing
first-two-trip expert. Camera recording is unnecessary for this diagnostic.

```bash
GRANULAR_CANARY_PROFILE=160 GRANULAR_CANARY_SEED=42 \
  GRANULAR_CANARY_MAX_STEPS=27000 \
  GRANULAR_CANARY_REPORT="$PWD/isaaclab/logs/granular_multicycle/repeated_pile_scoops/report.json" \
  ./isaaclab/run_granular_multicycle_canary.sh --continue-after-two \
  --earlier-toe-insert --stage-later-load --lift-before-curl --cleanup-scoops \
  --seam-roll-third-scoop --seam-roll-fourth-scoop --pile-selected-cut \
  --repeat-pile-scoops --episode-seconds 900 --max-productive-trips 8 \
  --no-delivery-seconds 180 --allow-failure
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/analyze_whole_pile_continuation.py \
  isaaclab/logs/granular_multicycle/repeated_pile_scoops/report.json \
  --reference isaaclab/logs/granular_multicycle/pile_selected_integration/continuous_fourth_scoop.json \
  --output-dir isaaclab/logs/granular_multicycle/repeated_pile_scoops/analysis
```

Progress accounting distinguishes a deposit leaving the receiver from a
previously settled particle being jostled by new material inside it. Temporary
unsettling is recorded and decreases the current stable count. Resettling the
same IDs does not reset the no-new-delivery clock. Final success still requires
every particle to be simultaneously stable inside the receiver.

The historical 1.8 m asset's continuous seed-42 run completed five trips with deliveries
`[6, 4, 2, 3, 2]`, transferring 17/160 particles. Its first four complete action
prefix hashes match the reference exactly. Trip six was rejected with no
certified retained load. The independent one-retry experiment repeated the same
five deliveries, then also rejected its deeper sixth-trip retry. Both reports
are retained under `logs/granular_multicycle/repeated_pile_scoops_v2/` and
`logs/granular_multicycle/repeated_pile_scoops_recovery_v1/`; neither passes the
whole-pile task. The latter used 3,687 MiB peak total GPU memory and 3.776 GiB
peak process RSS. Its 141 KiB local checkpoints allow short recovery probes.
`--scoop-recovery --save-local-checkpoints` opts into one bounded deeper retry
after a rejected load. Recovery lane selection now scores supported material
around that cut rather than averaging the closest front outliers; this change
requires its own physical probe and uninterrupted-run validation.

The learning sequence is continuous expert checks, designed randomization,
local-scoop data, a small ACT comparison, then deployment and recovery data.
The first learned skill covers entry through certified transport lift. The
existing supervisor retains approach, transport and unloading. Evaluation must
report the learned skill and the scripted supervisor separately, without silent
expert replacements of failed policy actions. Actor inputs remain RGB and
23 robot-state values, with four action outputs; privileged diagnostics never
enter the actor. First compare state-only ACT against RGB-plus-state ACT under
the same data split and physical evaluation conditions.

```bash
../env_lerobot/bin/python isaaclab/scripts/lerobot/prepare_granular_skill.py \
  --staging-dir isaaclab/logs/granular_rgb_episode_smoke_v2/staging \
  --output isaaclab/logs/granular_local_skill_v1/preparation.json
```

This command creates a zero-training preparation report for the two verified
18-second local windows in the recording. Each window is accepted only if its
certified payload IDs were subsequently delivered. Statistics exclude approach,
transport, unloading and privileged features. All windows from one physical
rollout must belong to the same train/validation/test split; action chunks must
stop at local window boundaries. One parent rollout is sufficient for an
interface smoke, and is explicitly insufficient for formal training readiness.

`scripts/lerobot/convert_granular_skill.py` materializes those windows as two
separate LeRobot episodes using a parent-rollout split plan. The verified local
smoke contains 1,080 frames and occupies 8,088,009 bytes. Its local handoff flag
is separate from `next.success`, which continues to mean whole-pile success.
The CPU preflight uses the cached ImageNet ResNet18 backbone and a 15,559,172
parameter ACT, with a 30-step prediction horizon and three actions per query.
The controlled vision comparison masks the RGB input while retaining the same
network and initial weights. It does not substitute simulator state for images.
All action chunks at local episode endings are padded inside that episode.
No optimizer, gradient update or trained manipulation policy is produced.

`collect-local-rgb` is the bounded camera collector for the designed source
fixtures. Its versioned recording scope is checkpoint-to-local-skill-to-verified
delivery, explicitly distinct from the full-reset four-trip recording. It
records checkpoint provenance and states that PhysX contact warm starts are not
restored. Global control-step indices map to local frame indices through the
recording origin. Collection readiness still requires actual physical canaries;
having the script or a format test does not pass that gate.

The first RGB source-position canary passed all three fixed-seed conditions,
with source shifts `0.00, 0.30, 0.60 m`, cut targets `7.56, 7.78, 8.01 m`, and
certified deliveries `[2, 4, 4]`. All initial 23-dimensional robot states and
camera poses were exactly equal, while the three local action trajectories
were distinct. `logs/granular_local_rgb_canaries_v1/` contains the condition
comparison, conversion report, and CPU ACT preflight. The combined local
LeRobot dataset contains three 540-frame episodes, totaling 1,620 frames and
11,940,627 bytes. All three are development canaries assigned to training;
independent validation/test conditions are still required before formal
training. The preflight produced no optimizer or gradient updates.

Split validation also groups identical initial skill states, so recording the
same checkpoint twice cannot create an independent holdout merely because
contact-cache differences cause later trajectories to diverge. The sixth-trip
recovery experiments remain failed diagnostics: correcting high-bucket entry,
physically retreating before lowering, and a guarded crowd prototype did not
yet certify a retained load. These attempts are excluded from expert data.

```bash
# The plan lists complete parent recordings and their train/validation/test split.
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  ../env_lerobot/bin/python isaaclab/scripts/lerobot/convert_granular_skill.py \
  --plan isaaclab/logs/granular_local_skill_v1/conversion_plan.json \
  --output-dir isaaclab/data/lerobot/wheel_loader_granular_local_scoop_smoke_v1 \
  --report isaaclab/logs/granular_local_skill_v1/conversion.json
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  ../env_lerobot/bin/python isaaclab/scripts/lerobot/preflight_granular_act.py \
  --config isaaclab/configs/act/granular_local_smoke_v1.json \
  --conversion-report isaaclab/logs/granular_local_skill_v1/conversion.json \
  --report isaaclab/logs/granular_local_skill_v1/act_cpu_preflight.json
```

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

## Sloped granular pile: local ACT pilot

The current granular research task retains the 160-particle sloped source and the receiving hopper.
Whole-task success still requires transferring the full inventory. A certified local scoop is a
separate milestone: supported particles must remain in the bucket during withdrawal and transport,
then their IDs must subsequently appear as stable new deliveries. Local success never changes the
whole-task success flag.

The pilot starts at the saved after-two-unloads state, rather than from a fresh task reset. Each
learning episode contains 540 control rows (18 seconds at 30 Hz), one mounted 320x240 RGB camera,
23 robot-state values and four actions (wheel, steering, boom, bucket). The 996-value privileged
state is retained for quality checks and evaluation only. Contact solver warm-start caches are not
part of checkpoint restoration.

`logs/granular_act_pilot_dataset_v2/execution.json` registers eight training, two validation and two
test scenarios with source position, vehicle position/yaw and initial blade posture variations.
All recordings in a cohort must use one frozen expert revision. The adaptive expert extends a
guarded cut when material has not reached the inner bucket, within the existing time, geometry
and clearance limits. Rejected cases remain diagnostic artifacts; they are not silently removed
from the experiment.

After every registered recording passes, `scripts/lerobot/convert_granular_skill.py` exports the
certified intervals. It rejects identical trajectories or initial states shared across splits and
computes numeric normalization from training intervals only. Preparation and bounded training are:

```bash
../env_lerobot/bin/python isaaclab/scripts/lerobot/prepare_granular_act_training.py \
  --config isaaclab/configs/act/granular_local_smoke_v1.json \
  --conversion-report isaaclab/logs/granular_act_pilot_dataset_v2/conversion.json \
  --output isaaclab/logs/granular_act_pilot_dataset_v2/training_plan.json

./isaaclab/run_granular_act_pilot.sh \
  --plan isaaclab/logs/granular_act_pilot_dataset_v2/training_plan.json \
  --mode rgb_and_robot_state \
  --output-dir isaaclab/runs/granular_local_act_v2_rgb
```

The second arm uses `masked_rgb_and_robot_state` and a separate fresh output directory. Both arms
share architecture, initialization, training rows and optimizer budget (at most 1,000 updates,
batch size two, zero data-loader workers). Only validation error selects the checkpoint. Test
episodes are never used for normalization or checkpoint selection. A completed training run does
not establish physical task success.

`scripts/lerobot/evaluate_granular_act_pair.py` first checks an independent physical grader against
a known scripted expert rollout, then evaluates both trained actors on the same seen control and
the two registered test initial states. ACT runs on CPU in `../env_act` and receives only RGB and
robot state through a local socket. Isaac runs in `../IsaacLab/env_isaaclab`. After the 18-second
learned skill passes its handoff check, the unchanged scripted supervisor handles transportation
and unloading. Failed learned actions are not replaced with expert actions. Evaluation reports
distinguish completed measurement, local delivery success and full-pile success.

Simulation, training and evaluation use the same exclusive run lock. Camera runs use one headless
environment. Resource wrappers require 14,000 MiB free GPU memory and 16 GiB available RAM before
launch, and stop above 18,000 MiB total GPU use or below 8 GiB available RAM. Run the two training
arms and all simulator evaluations sequentially.

The first measured pilot is recorded in
`logs/granular_act_pilot_dataset_v2/mainline_status.json`. All 12 expert cases passed, delivering
4–7 new particles each. Conversion verified 6,480 synchronized rows; normalization used only the
4,320 training rows. Both 15,559,172-parameter ACT arms completed 1,000 optimizer updates from
identical initial weights. The independent grader reproduced a six-particle expert delivery.
Both learned actors failed the seen control and both test cases, without expert replacement or
hard safety violations. The paired report is
`logs/granular_act_pilot_evaluation_v1/report.json`.

The startup audit found substantially larger errors at the initial frame. In the seen RGB rollout,
ACT commanded forward motion before preparing the blade and subsequently stagnated. The three
matched source conditions also used nearly the same actual deep cut (curl-start x span 0.0123 m),
so this pilot does not establish a visual advantage. Correcting startup and transition behavior on
training/validation cases is the next gate. Exact collection, training and evaluation sources are
archived under `logs/granular_act_pilot_dataset_v2/source_snapshot/` before further revisions.

Startup-balanced sampling is implemented in `granular_sampling.py` and
`scripts/lerobot/run_granular_act_repair.py`. Initial frames, early motion, action transitions and
uniform training rows each receive one quarter of the sampling probability. Validation startup
and uniform action errors jointly select the checkpoint; repair training does not evaluate test
episodes. `scripts/lerobot/evaluate_granular_act_development.py` rejects test scenarios and reuses
the successful expert grader control only while its checked simulation and grader sources match.

`collect_granular_intervention.py` reproduces a recorded training-case ACT failure using its exact
initial checkpoint and executed actions, then records only the scripted expert takeover. The
first intervention reproduced all 540 robot-state rows with zero measured error and delivered
seven new particles. It is a scripted expert recovery demonstration, not a human annotation.
The converter rejects assigning these training-derived interventions to validation or test.
The augmented dataset contains 13 episodes and 7,020 rows, with 9/2/2 episode splits and numeric
normalization from 4,860 training rows only.

The corresponding 1,000-update RGB actor achieved the local scoop-and-delivery milestone on the
registered `entry_raise` training condition (four certified carried-and-delivered IDs, eight new
receiver IDs total), and on `validation015` (two certified IDs, five new receiver IDs total).
The nominal `source030` and `validation045` conditions still failed. ACT controls the first 18 seconds; the unchanged
supervisor then handles transport and unloading. These are local feasibility results from saved
states, not stable full-pile completion or evidence of a visual advantage. Follow-up reports,
videos, split-lineage rejection checks and frozen sources are under
`logs/granular_act_intervention_v1/`.

The frozen-model stationary preparation comparison is under
`logs/granular_act_preparation_v4/`. Its helper uses only robot kinematics and the known rigid
support surface, commands zero wheel velocity, keeps chassis displacement below 0.10 m, requires
0.10 s of entry readiness, and refuses learned-skill credit if preparation qualified any pickup.
Each command records its controller owner. Complete success decreased from 2/4 direct conditions
to 1/4 prepared conditions, so preparation remains opt-in. The nominal condition gained a valid
four-particle local pickup but later failed the wheel/material safety check during transport.
The same frozen ACT also kept the boom near its lower limit at handoff, unlike the expert's
raised transport pose. Local carried load alone therefore does not establish complete delivery.

`hold_aliasing_audit.json` in that comparison records another data issue: the expert holds a
nearly unchanged pose from about 10.3 s until a fixed 14 s lift transition, while ACT receives no
elapsed skill time or expert phase. At 13 versus 14 s, normalized joint positions differ by only
`1.22e-5`, but commanded actions begin changing. This is evidence of ambiguous timer-dependent
supervision for the current-frame actor; it does not by itself prove the cause of every failure.

`EventDrivenScoopExpert` is a separate candidate expert. It preserves the existing scoop and
delivery checks, and starts transport lifting after withdrawal has completed, the carried load
is certified, and chassis speed is below 0.03 m/s. The fixed 14 s value is only a failure budget,
not a successful lift trigger. Three camera-free, seed-42 physics canaries passed at source
translations 0.00/0.30/0.60 m, with lift starts at 10.97/10.73/10.77 s and new receiver counts
5/6/4. The fully certified carried-and-delivered counts are 5/6/3. Reports and frozen sources are
under `logs/granular_event_lift_v1/`.

The candidate's RGB cohort reuses the original 8/2/2 scenario assignments and is registered under
`logs/granular_act_event_dataset_v1/execution.json`. `collect-event-rgb` selects its dedicated
collector; expert provenance includes the event controller and load-measurement implementation.
It must finish physical collection and homogeneous-revision conversion before new training.
Earlier datasets, trained checkpoints and the default registered expert remain unchanged.

`scripts/lerobot/run_granular_event_pipeline.py` is the bounded candidate lifecycle runner. It
requires the complete registered cohort, records a same-revision expert recovery from a measured
training-case failure, and uses `prepare_granular_pilot_cohort.py` to convert the homogeneous
cohort and recompute training-only normalization. It then runs the RGB and masked-RGB arms
sequentially for 1,000 updates each, checks their common initial weights, and verifies the expert
against the independent physical grader. Both arms must pass the registered seen control and
both validation conditions before the final paired test evaluation is allowed. A failed
development gate records `needs_policy_iteration` and leaves test episodes unexecuted.

The runner archives its execution sources and writes stage receipts with report hashes. Pass
`--resume` with the same inputs and output directory to reuse completed matching stages after an
interruption. Dataset and checkpoint hashes are rechecked. Incomplete or unsuccessful stages
require diagnosis and an explicit preserved retry; they are not silently overwritten. The
collector similarly reuses already verified cases, so a terminated recording does not require
recollecting the successful prefix.

For the event candidate, deployment also records root position, route phase, wheel/material
contact counts, the measured handoff joint pose, and an observable terminal snapshot when no
automatic reset occurred. These are evaluation artifacts; actor inputs remain RGB plus the
23-value robot state. `--expert-profile event` selects the candidate expert for grader controls.
`evaluate_granular_act_pair.py --test-only --grader-reference <verified-report>` reuses a matching
expert control after development checks, avoiding repeated calibration or seen-case evaluation.
