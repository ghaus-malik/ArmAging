"""SO-101 lift task with simulated hardware aging.

Five aging factors, all applied on top of Squint's SO101LiftCube-v1 (wrist camera, domain
randomization on, as in Squint training):

  weak     servo weakening: arm joint stiffness, damping and torque limit multiplied by
           (1 - weak). Stands in for heat and wear.
  friction extra joint friction on the arm joints (N m). Stands in for gear wear and dirt.
  offset   calibration drift (rad, one value per arm joint). The encoder reads
           physical + offset, so the controller drives the joint to target - offset and the
           policy sees qpos + offset. A real encoder offset behaves the same way.
  lag      control latency in steps of 100 ms (actions are applied lag steps late).
  cam      wrist camera mount drift: position offset (mm) and rotation offset (deg).

Aging comes from the `aging` kwarg or the AGING_JSON environment variable (used when the
Squint trainer creates the env). A spec with "random": true samples every factor per
episode from [0, value] (used to train the robust policy).
"""
import json
import os
import sys

import numpy as np
import torch
from mani_skill.utils.registration import register_env

SQUINT = os.environ.get("SQUINT_DIR", os.path.expanduser("~/p02/squint"))
if SQUINT not in sys.path:
    sys.path.insert(0, SQUINT)
from envs.lift import LiftCube  # noqa: E402

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
BASE_STIFF, BASE_DAMP, BASE_FORCE = 1e3, 1e2, 100.0
MAX_LAG = 3

DEFAULT = dict(weak=0.0, friction=0.0, offset=[0.0] * 5, lag=0, cam_pos=[0.0] * 3, cam_rot=[0.0] * 3,
               random=False)


def parse(aging):
    if aging is None:
        aging = json.loads(os.environ.get("AGING_JSON", "{}"))
    out = dict(DEFAULT)
    out.update(aging or {})
    return out


@register_env("SO101LiftCubeAged-v1", max_episode_steps=50)
class AgedLiftCube(LiftCube):
    def __init__(self, *args, aging=None, **kwargs):
        self.aging = parse(aging)
        self._aging_ready = False
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ setup
    def _setup_aging(self):
        n, dev = self.num_envs, self.device
        a = self.aging
        self.ag_weak = torch.full((n,), float(a["weak"]), device=dev)
        self.ag_fric = torch.full((n,), float(a["friction"]), device=dev)
        self.ag_offset = torch.tensor(a["offset"], dtype=torch.float32, device=dev).repeat(n, 1)
        self.ag_lag = torch.full((n,), int(a["lag"]), dtype=torch.long, device=dev)
        self.ag_cam_pos = torch.tensor(a["cam_pos"], dtype=torch.float32, device=dev).repeat(n, 1) / 1000.0
        self.ag_cam_rot = torch.deg2rad(torch.tensor(a["cam_rot"], dtype=torch.float32, device=dev)).repeat(n, 1)
        self.ag_queue = None
        self.arm_idx = [self.agent.robot.active_joints_map[j] for j in ARM]
        self.arm_cols = torch.tensor([i for i, j in enumerate(self.agent.robot.active_joints) if j.name in ARM],
                                     device=dev)
        ctrl = self.agent.controller
        ctrl = ctrl.controllers.get("arm", ctrl) if hasattr(ctrl, "controllers") else ctrl
        self._ctrl = ctrl
        # calibration offset: the physical drive target is the commanded target minus the offset
        orig_set = ctrl.set_drive_targets
        env = self

        def set_drive_targets(targets):
            t = targets.clone()
            t[:, env.arm_cols] = t[:, env.arm_cols] - env.ag_offset
            return orig_set(t)
        ctrl.set_drive_targets = set_drive_targets
        self._aging_ready = True

    def _load_agent(self, options):
        super()._load_agent(options)
        # PhysX GPU ignores drive changes after the sim is built, so servo and friction aging
        # are applied here, at load time. In random mode they are sampled once per env.
        # ManiSkill disables gravity on robot links by default. A real SO-101's servos hold the
        # arm up against gravity, which is what makes weak servos sag, so gravity is turned back
        # on (every week, week 0 included).
        for link in self.agent.robot.links:
            link.disable_gravity = False
        self._setup_aging()
        if self.aging["random"]:
            n = self.num_envs
            self.ag_weak[:] = float(self.aging["weak"]) * torch.rand(n, device=self.device)
            self.ag_fric[:] = float(self.aging["friction"]) * torch.rand(n, device=self.device)
        self._apply_drives(torch.arange(self.num_envs, device=self.device))

    def _sample_random(self, env_idx):
        a, b = self.aging, len(env_idx)
        u = lambda *s: torch.rand(*s, device=self.device)  # noqa: E731
        off = torch.tensor(a["offset"], dtype=torch.float32, device=self.device)
        self.ag_offset[env_idx] = off * (2 * u(b, 5) - 1)
        self.ag_lag[env_idx] = torch.randint(0, int(a["lag"]) + 1, (b,), device=self.device)
        cp = torch.tensor(a["cam_pos"], dtype=torch.float32, device=self.device) / 1000.0
        cr = torch.deg2rad(torch.tensor(a["cam_rot"], dtype=torch.float32, device=self.device))
        self.ag_cam_pos[env_idx] = cp * (2 * u(b, 3) - 1)
        self.ag_cam_rot[env_idx] = cr * (2 * u(b, 3) - 1)

    def _apply_drives(self, env_idx):
        idx = env_idx.cpu().numpy().tolist()
        w = (1 - self.ag_weak).clamp(0.02, 1).cpu().numpy()
        f = self.ag_fric.cpu().numpy()
        for j in self.arm_idx:
            for i in idx:
                j._objs[i].set_drive_properties(BASE_STIFF * w[i], BASE_DAMP * w[i], force_limit=BASE_FORCE * w[i])
                j._objs[i].set_friction(float(f[i]))

    # ------------------------------------------------------------------ episode
    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        if self.aging["random"]:
            self._sample_random(env_idx)
        if self.ag_queue is not None:
            self.ag_queue[:, env_idx] = 0

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        # ManiSkill resets the controller after _initialize_episode, setting its target to the
        # physical qpos. On a real arm the starting target is the encoder reading (physical + offset).
        if self._aging_ready and self.ag_offset.abs().sum() > 0:
            tq = self._ctrl._target_qpos.clone()
            tq[:, self.arm_cols] = self.agent.robot.get_qpos()[:, self.arm_cols] + self.ag_offset
            self._ctrl._target_qpos = tq
        return obs, info

    def step(self, action):
        if self._aging_ready and int(self.ag_lag.max()) > 0:
            a = torch.as_tensor(action, device=self.device, dtype=torch.float32)
            if a.dim() == 1:
                a = a[None]
            if self.ag_queue is None:
                self.ag_queue = torch.zeros(MAX_LAG + 1, *a.shape, device=self.device)
            self.ag_queue = torch.roll(self.ag_queue, 1, 0)
            self.ag_queue[0] = a
            delayed = self.ag_queue[self.ag_lag.clamp(0, MAX_LAG), torch.arange(a.shape[0], device=self.device)]
            # the gripper command is delayed too (it shares the servo bus)
            action = delayed
        return super().step(action)

    # ------------------------------------------------------------------ observations
    def _get_obs_agent(self):
        obs = super()._get_obs_agent()
        if self._aging_ready:
            q = obs["noisy_qpos"].clone()
            q[:, self.arm_cols] = q[:, self.arm_cols] + self.ag_offset
            obs["noisy_qpos"] = q
        return obs

    def _update_wrist_camera_pose(self):
        if not self._aging_ready or (self.ag_cam_pos.abs().sum() == 0 and self.ag_cam_rot.abs().sum() == 0):
            return super()._update_wrist_camera_pose()
        # same as Squint's version, with a per-env mount offset added to the base pose
        from mani_skill.utils.structs.pose import Pose
        config = self.domain_randomization_config
        gripper_pose = self.agent.robot.links_map["gripper_link"].pose
        base = torch.tensor(self.WRIST_CAMERA_BASE_POS, device=self.device) + self.ag_cam_pos
        rot = torch.tensor(self.WRIST_CAMERA_BASE_ROT_RAD, device=self.device, dtype=torch.float32) + self.ag_cam_rot
        if self.domain_randomization:
            r = 2 * torch.rand(self.num_envs, 6, device=self.device) - 1
            base = base + torch.tensor(config.wrist_camera_pos_noise, device=self.device) * r[:, :3]
            rot = rot + torch.tensor(config.wrist_camera_rot_noise, device=self.device, dtype=torch.float32) * r[:, 3:]
        roll, pitch, yaw = rot[:, 0], rot[:, 1], rot[:, 2]
        cj, sj = torch.cos(pitch / 2), torch.sin(pitch / 2)
        ck, sk = torch.cos(yaw / 2), torch.sin(yaw / 2)
        ci, si = torch.cos(roll / 2), torch.sin(roll / 2)
        q_w, q_x, q_y, q_z = cj * ck, sj * sk, sj * ck, cj * sk
        q = torch.stack([q_w * ci - q_x * si, q_w * si + q_x * ci, q_y * ci + q_z * si, q_z * ci - q_y * si], -1)
        self.wrist_camera_mount.set_pose(gripper_pose * Pose.create_from_pq(p=base, q=q))

    # ------------------------------------------------------------------ telemetry
    def tracking_error(self):
        """Mean |commanded target - encoder reading| over the arm joints (rad), per env."""
        q = self.agent.robot.get_qpos()[:, self.arm_cols] + self.ag_offset
        return (self._ctrl._target_qpos[:, self.arm_cols] - q).abs().mean(-1)
