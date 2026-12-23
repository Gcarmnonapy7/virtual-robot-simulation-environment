"""Pick-and-place from a camera: the robot finds the cube in an image instead of being told where it is.

  robosim-vision train --out runs/cube_vision
  robosim-vision eval --vision runs/cube_vision/vision.pt --policy runs/pick_place_dagger --video videos/vision.mp4

The robot looks once from its start pose, while the arm isn't blocking the view. A small network turns
that image into the cube's position and rotation. After that the robot tracks the cube with its own
joint and finger sensors: once the fingers stall on something, the cube is wherever the gripper is.
The place spot is still given as coordinates, as a command to the robot would be.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch
from stable_baselines3 import SAC
from torch import nn

import robosim  # noqa: F401
from robosim.envs.manipulator import PickPlaceEnv

SIZE = 192  # rendered image
CROP = 40   # close-up around the cube, in full-resolution pixels
XY_CENTER, XY_SCALE = np.array([0.14, 0.0]), 0.1
CUBE_Z = 0.0125


class Eye:
    """Renders the overhead camera, optionally varying light, cube color, aim and sensor noise."""

    def __init__(self, env: PickPlaceEnv):
        self.env, m = env, env.model
        m.vis.quality.shadowsize = 1024  # must be set before the renderer is created
        self.renderer = mujoco.Renderer(m, SIZE, SIZE)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.cam, self.cube = m.camera("overhead").id, m.geom("cube").id
        self.nominal = [a.copy() for a in (m.light_diffuse, m.light_pos, m.geom_rgba, m.cam_pos)]

    def restore(self):
        m = self.env.model
        for a, b in zip((m.light_diffuse, m.light_pos, m.geom_rgba, m.cam_pos), self.nominal):
            a[:] = b

    def project(self, point: np.ndarray) -> np.ndarray:
        """Where a 3D point appears in the image, from -1 to 1 in each direction."""
        d, m = self.env.data, self.env.model
        x, y, z = d.cam_xmat[self.cam].reshape(3, 3).T @ (point - d.cam_xpos[self.cam])
        f = 1 / np.tan(np.radians(m.cam_fovy[self.cam]) / 2)
        return np.array([x / -z * f, -y / -z * f])

    def look(self, rng: np.random.Generator | None = None) -> np.ndarray:
        env, m = self.env, self.env.model
        if rng is not None:
            diffuse, pos, rgba, cam = self.nominal
            m.light_diffuse[:] = diffuse * rng.uniform(0.5, 1.2)
            m.light_pos[:] = pos + rng.uniform(-0.15, 0.15, pos.shape)
            m.geom_rgba[self.cube, :3] = np.clip(rgba[self.cube, :3] + rng.uniform(-0.15, 0.15, 3), 0, 1)
            m.cam_pos[self.cam] = cam[self.cam] + rng.uniform(-0.002, 0.002, 3)
            mujoco.mj_forward(m, env.data)
        self.renderer.update_scene(env.data, camera="overhead")
        image = self.renderer.render().copy()
        if rng is not None:
            noisy = image + rng.normal(0, 4, image.shape)
            image = np.clip(noisy, 0, 255).astype(np.uint8)
            self.restore()
            mujoco.mj_forward(m, env.data)
        return image


class CubeFinder(nn.Module):
    """Two steps, like glancing and then focusing.

    1. The whole image at half resolution -> cube x, y. A soft-argmax over attention maps gives
       sub-pixel precision; the first map is trained to sit on the cube.
    2. A full-resolution close-up around that spot -> cos/sin of 4*yaw.
    """

    def __init__(self, width=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, 4, 1),
        )
        self.position = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 2))
        self.rotation = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 2),
        )

    def find(self, x):
        """Returns (scaled x, y; the cube's place in the image from -1 to 1)."""
        heat = self.features(nn.functional.avg_pool2d(x, 2))
        h, w = heat.shape[-2:]
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        where = heat.flatten(2).softmax(-1) @ torch.stack([xs.flatten(), ys.flatten()], -1)
        return self.position(where.flatten(1)), where[:, 0]

    def angle(self, x, center):
        px = ((center + 1) / 2 * SIZE - CROP / 2).round().long().clamp(0, SIZE - CROP)
        crops = torch.stack([img[:, v:v + CROP, u:u + CROP] for img, (u, v) in zip(x, px.tolist())])
        return self.rotation(crops)

    def forward(self, x):
        xy, center = self.find(x)
        return torch.cat([xy, self.angle(x, center)], 1)

    @torch.no_grad()
    def locate(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        out = self(to_tensor(image[None]))[0].numpy()
        return out[:2] * XY_SCALE + XY_CENTER, float(np.arctan2(out[3], out[2]) / 4)


def to_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(images).permute(0, 3, 1, 2).float() / 255 - 0.5


def make_dataset(n, seed):
    env = PickPlaceEnv()
    eye, rng = Eye(env), np.random.default_rng(seed)
    images, labels = np.empty((n, SIZE, SIZE, 3), np.uint8), np.empty((n, 6), np.float32)
    env.reset(seed=seed)
    for i in range(n):
        env.reset()
        images[i] = eye.look(rng)
        yaw = 4 * env.cube_yaw
        labels[i] = [*((env.cube_pos[:2] - XY_CENTER) / XY_SCALE), np.cos(yaw), np.sin(yaw),
                     *eye.project(env.cube_pos)]
    return images, labels


def errors(model, images, labels):
    model.eval()
    with torch.no_grad():
        out = np.concatenate([model(to_tensor(b)).numpy() for b in np.array_split(images, len(images) // 64 + 1)])
    mm = np.linalg.norm(out[:, :2] - labels[:, :2], axis=1) * XY_SCALE * 1000
    a, b = np.arctan2(out[:, 3], out[:, 2]), np.arctan2(labels[:, 3], labels[:, 2])
    deg = np.degrees(np.abs(np.angle(np.exp(1j * (a - b)))) / 4)
    return mm, deg


def train(args):
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images, labels = make_dataset(args.images, 500_000 + args.seed)
    test_images, test_labels = make_dataset(400, 700_000 + args.seed)
    print(f"rendered {len(images)} training and {len(test_images)} test images", flush=True)
    model = CubeFinder()
    steps = args.epochs * (len(images) // 64)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    y = torch.as_tensor(labels)
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(images))
        for idx in order[:len(images) // 64 * 64].split(64):
            x = to_tensor(images[idx.numpy()])
            xy, center = model.find(x)
            # Close-ups are cut around the true spot, jittered so small position errors don't matter.
            angle = model.angle(x, y[idx, 4:] + (torch.rand(len(idx), 2) - 0.5) * 0.04)
            loss = (nn.functional.smooth_l1_loss(xy, y[idx, :2], beta=0.05)
                    + nn.functional.smooth_l1_loss(center, y[idx, 4:], beta=0.05)
                    + 0.3 * nn.functional.mse_loss(angle, y[idx, 2:4]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        mm, deg = errors(model, test_images, test_labels)
        print(f"epoch {epoch}: position error {mm.mean():.1f} mm (95% within {np.percentile(mm, 95):.1f}), "
              f"rotation error {deg.mean():.1f} deg (95% within {np.percentile(deg, 95):.1f})", flush=True)
    torch.save(model.state_dict(), out / "vision.pt")
    print(f"saved {out / 'vision.pt'}")


class CubeTracker:
    """Cube pose from one look, then from the gripper. Never reads the true cube pose."""

    def __init__(self, env: PickPlaceEnv, xy: np.ndarray, yaw: float):
        self.env, self.pos, self.yaw, self.held = env, np.array([*xy, CUBE_Z]), yaw, False

    def update(self):
        env = self.env
        finger = env.data.qpos[env.finger_qpos]
        command = env.data.ctrl[env.gripper_ctrl]
        near = np.linalg.norm(env.tcp_pos - self.pos) < 0.03
        if near and command > 0.017 and 0.010 < finger < 0.017:  # told to close further, but blocked
            self.held = True
        elif self.held and command < 0.012:                       # let go: it stays on the table here
            self.held = False
            self.pos[2] = CUBE_Z
        if self.held:
            q = env.data.qpos[env.arm_qpos]
            self.pos, self.yaw = env.tcp_pos, q[0] - q[4]         # the fingers line the cube up
        return self.pos, self.yaw


def evaluate(args):
    finder = CubeFinder()
    finder.load_state_dict(torch.load(args.vision, weights_only=True))
    finder.eval()
    policy = SAC.load(Path(args.policy) / "best_model.zip", device="cpu")
    env = PickPlaceEnv(render_mode="rgb_array")
    eye, rng = Eye(env), np.random.default_rng(args.seed)
    wins, seen_mm, frames = [], [], []
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        image = eye.look(rng)
        xy, yaw = finder.locate(image)
        seen_mm.append(np.linalg.norm(xy - env.cube_pos[:2]) * 1000)
        tracker = CubeTracker(env, xy, yaw)
        inset = image
        done, hold = False, 0
        while not done:
            obs = env.build_obs(*tracker.update())
            _, _, _, done, info = env.step(policy.predict(obs, deterministic=True)[0])
            if args.video and ep < args.record and hold < 20:
                frame = env.render().copy()
                frame[8:8 + inset.shape[0], 8:8 + inset.shape[1]] = inset  # what the robot saw
                frames.append(frame)
            hold += info["is_success"]
        wins.append(info["is_success"])
    print(f"success {np.mean(wins):.0%} over {len(wins)} episodes | "
          f"camera position error {np.mean(seen_mm):.1f} mm (worst {np.max(seen_mm):.1f})")
    if args.video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=25)
        print(f"video: {args.video}")
    return float(np.mean(wins))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default="runs/cube_vision")
    t.add_argument("--images", type=int, default=5000)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--vision", default="pretrained/pick_place/vision.pt")
    e.add_argument("--policy", default="pretrained/pick_place")
    e.add_argument("--episodes", type=int, default=50)
    e.add_argument("--seed", type=int, default=2000)
    e.add_argument("--video")
    e.add_argument("--record", type=int, default=3, help="episodes to put in the video")
    args = p.parse_args(argv)
    return {"train": train, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
