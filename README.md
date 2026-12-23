# virtual-robot-simulation-environment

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
pytest                                               # 16 tests, ~20 s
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

Reacher, `configs/reacher_sac.yaml` (60,000 steps, about 10 minutes on 4 CPU cores):

| Policy | Success rate (50 episodes) | Mean episode return |
|---|---|---|
| Random actions | 0% | -437 |
| Trained SAC | 60% | +51 |

The trained model is included, so you can try it without training:

```bash
robosim-eval pretrained/reacher_sac --episodes 50
```

Returns were still rising at the end, so longer training (`--timesteps 200000`) should do better.
A hand-written Jacobian controller reaches 97%, which shows the task is fully solvable.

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
  envs/manipulator.py         manipulator model helpers + reach task
  control.py                  inverse kinematics, scripted pick-and-place (robosim-pick-demo)
  config.py                   YAML -> dataclasses
  train.py                    robosim-train
  evaluate.py                 robosim-eval
  view.py                     robosim-view
pretrained/reacher_sac/       trained 2-joint arm policy and its config
tests/                        env checks + end-to-end train/eval smoke test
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
and motor strength by ±20%, so the policy can't rely on exact simulator physics.
