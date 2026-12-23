# virtual-robot-simulation-environment

[![tests](https://github.com/Gcarmnonapy7/virtual-robot-simulation-environment/actions/workflows/tests.yml/badge.svg)](https://github.com/Gcarmnonapy7/virtual-robot-simulation-environment/actions/workflows/tests.yml)

`robosim`: a Python package for simulating and training robots.

A starter project for **simulating and training robots** with reinforcement learning.

| Layer | Tool |
|---|---|
| Physics simulation | [MuJoCo](https://mujoco.org) |
| Environment API | [Gymnasium](https://gymnasium.farama.org) |
| Training algorithms (SAC, PPO, TD3) | [Stable-Baselines3](https://stable-baselines3.readthedocs.io) |
| Experiment tracking | TensorBoard, YAML configs, checkpoints |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or: uv venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                               # full test suite, 1-2 min
```

Rendering without a display uses EGL (`MUJOCO_GL=egl`, the default). On Linux servers you may need
`apt-get install libegl1 libgl1`. On a desktop, `MUJOCO_GL=glfw` is used for the live viewer.

## Usage

```bash
# Train (config-driven); results go to runs/<name>_<timestamp>/
robosim-train configs/reacher_sac.yaml
robosim-train configs/reacher_sac.yaml --timesteps 5000            # quick try
robosim-train configs/reacher_sac.yaml --resume runs/<run>/checkpoints/model_20000_steps.zip

# Evaluate: success rate + video (runs/<run>/rollout.mp4)
robosim-eval runs/<run>
robosim-eval --random                                              # untrained baseline

# Watch live in the 3D viewer (on a machine with a display)
robosim-view runs/<run>

# Training curves
tensorboard --logdir runs
```

## Results

All trained models are in `pretrained/`, so you can run them without training. Success rates are from
fresh random episodes that were not used for training or for choosing the model.

| Robot and task | How it learned | Success | Try it |
|---|---|---|---|
| 5-DOF arm: pick up a cube and place it | Imitation (DAgger) | **99.5%** of 200 | `robosim-eval pretrained/pick_place` |
| Same, finding the cube with a camera | Imitation + vision network | **99%** of 200 | `robosim-vision eval --video videos/camera.mp4` |
| 5-DOF arm: reach a 3D point (within 1 cm) | Reinforcement learning (SAC) | **97%** of 200 | `robosim-eval pretrained/manipulator_reach` |
| 2-joint arm: reach a point (within 1.5 cm) | Reinforcement learning (SAC) | **97.5%** of 200 | `robosim-eval pretrained/reacher_sac` |

Videos: [camera pick-and-place](docs/camera_pick_place.mp4) (the inset is what the robot saw) |
[5-DOF reaching](docs/manipulator_reach.mp4) | [2-joint reaching](docs/reacher.mp4) | [scripted pick-and-place](docs/pick_place.mp4)

### How pick-and-place is learned

1. **An expert** (`expert.py`) solves the task using the simulator's exact cube position. It only reacts to
   the current state, so it can also recover from mistakes.
2. **DAgger** (`imitation.py`): the network drives, the expert labels what it should have done, and the
   network trains on those labels. This beats copying perfect runs, because it also learns to correct errors.
3. **A camera** (`vision.py`): the robot takes one overhead picture before moving. A small network finds the
   cube (0.7 mm average error) and its angle (0.6 degrees). After that, the robot relies on its own joint and
   finger sensors. The place spot is given as coordinates.

```bash
robosim-imitate --rounds 16 --fit-steps 5000 --eval-episodes 100 --out runs/pick_place   # ~20 min on 2 CPU cores
robosim-vision train --images 4000 --epochs 12 --out runs/cube_vision
robosim-vision eval --vision runs/cube_vision/vision.pt --policy runs/pick_place
```

## Project layout

```
configs/                      experiment configs (env, algorithm, hyperparameters)
  reacher_sac.yaml            custom arm, SAC
  reacher_ppo_randomized.yaml 8 parallel envs + domain randomization
  manipulator_reach_sac.yaml  5-DOF arm, reach random 3D points
  ant_sac.yaml                built-in 4-legged Ant robot
src/robosim/
  assets/reacher_arm.xml      2-joint arm model (MJCF)
  assets/manipulator_5dof.xml 5-DOF arm with gripper and a cube (MJCF)
  envs/base.py                MujocoRobotEnv: reusable base for any robot
  envs/reacher.py             Reacher task: reward, observations, reset
  envs/manipulator.py         manipulator model helpers, reach and pick-and-place tasks
  expert.py                   pick-and-place teacher for imitation learning
  imitation.py                DAgger training (robosim-imitate)
  vision.py                   find the cube with a camera (robosim-vision)
  control.py                  inverse kinematics, scripted pick-and-place (robosim-pick-demo)
  config.py                   YAML -> dataclasses
  train.py                    robosim-train
  evaluate.py                 robosim-eval
  view.py                     robosim-view
pretrained/                   trained models and their configs
tests/                        physics, control, training, vision and pretrained-model checks
.github/workflows/tests.yml   runs the tests on every push
runs/                         training outputs (git-ignored)
```

## Robots included

### 5-DOF desktop manipulator with gripper

[![5-DOF arm carrying a cube](docs/manipulator.png)](docs/pick_place.mp4)

[Watch the pick-and-place video](docs/pick_place.mp4)

A desktop arm on a square base plate, built like small servo-driven education arms:
base yaw, shoulder, elbow, wrist pitch and wrist roll joints, plus a parallel two-finger gripper.
Every joint is a position-controlled servo, so commands are joint angles.

- Model: `src/robosim/assets/manipulator_5dof.xml` (about 0.5 kg, 38 cm reach, 5.2 cm gripper opening)
- **`robosim/ManipulatorReach-v0`**: move the gripper tip to random 3D points (16 observations, 5 actions).
  Train it with `robosim-train configs/manipulator_reach_sac.yaml`.
- **`robosim/PickPlace-v0`**: pick up a randomly placed and rotated cube and set it on a marked spot
  (32 observations, 6 actions). See [how it is learned](#how-pick-and-place-is-learned).
- **Classical control** (`robosim/control.py`): inverse kinematics plus a scripted pick-and-place that
  succeeds in 20 of 20 random trials, placing the cube within 3 mm. Use it as a baseline for learned policies:

  ```bash
  robosim-pick-demo --trials 3 --video videos/pick_place.mp4
  ```

### 2-joint reacher

- **`robosim/Reacher-v0`**: a 2-joint arm that has to put its fingertip on a random target.
  It has 8 observations and 2 motor torques. Success means the fingertip is within 1.5 cm of the target.
- **Any Gymnasium MuJoCo robot**: `Ant-v5`, `Humanoid-v5`, `Walker2d-v5`, `HalfCheetah-v5`, `Hopper-v5`,
  `Pusher-v5`. Point `env.id` in a config at one of them.

## Adding your own robot

1. Write or download its MJCF model into `src/robosim/assets/`. [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
   has high-quality models of real robots (Franka Panda, UR5e, Unitree Go2, Shadow Hand...).
2. Subclass `MujocoRobotEnv` and implement `_reset_task`, `_get_obs` and `_compute_reward`.
3. Register it in `envs/__init__.py` and add a YAML config.

## Sim-to-real

Set `domain_randomization: true` in a config. Each episode then perturbs link masses, joint damping
and motor strength (or servo stiffness) by ±20%, so the policy can't rely on exact simulator physics.

Everything here has only been tested in simulation, and the pretrained models were trained without this
randomization. Before using a real arm, match the model's sizes, masses, servo behavior and camera
position to it, then retrain.

## License

[MIT](LICENSE)
