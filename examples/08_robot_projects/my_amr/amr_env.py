"""08-2 자율이동로봇 장애물 회피 과제 (Direct 방식).

차동 구동 로봇을 운동학 모델로 단순화하고, 2D LiDAR를 광선-원 교차 계산으로 만든 경량 과제입니다.
물리 엔진의 접촉 대신 거리 계산으로 충돌을 판정하므로, 수천 개 환경을 몇 분 만에 학습할 수 있습니다.

- 경기장: 한 변 8m 정사각형 벽 안, 반지름 0.2~0.5m 원기둥 장애물 8개
- 출발: 왼쪽 끝(x=-3.2), 목표: 오른쪽 끝(x=3.2), y는 각각 무작위
- 행동 2개: 전진 속도(0~1m/s), 회전 속도(-2~2rad/s)
- 관측 41개: LiDAR 36빔 거리, 목표까지 거리·방향(cos, sin), 직전 행동 2개
- 성공: 목표 0.3m 안에 도착. 실패: 장애물·벽 충돌 또는 30초 초과
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


@configclass
class AmrSceneCfg(InteractiveSceneCfg):
    """바닥과 조명만 둡니다. 로봇과 장애물은 텐서로 계산합니다."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)))
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DistantLightCfg(intensity=2000.0))


@configclass
class AmrAvoidEnvCfg(DirectRLEnvCfg):
    """과제 전체 설정. 제어 주기 10Hz, 에피소드 30초."""

    decimation = 5
    episode_length_s = 30.0
    action_space = 2
    observation_space = 41
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 50, render_interval=decimation)
    scene: AmrSceneCfg = AmrSceneCfg(num_envs=4096, env_spacing=10.0, replicate_physics=True)

    # 로봇과 경기장
    arena_half = 4.0  # 벽까지 거리 [m]
    robot_radius = 0.2  # [m]
    max_lin_vel = 1.0  # [m/s]
    max_ang_vel = 2.0  # [rad/s]
    goal_tolerance = 0.3  # [m]
    num_obstacles = 8
    obstacle_radius_range = (0.2, 0.5)  # [m]
    obstacle_clearance = 0.8  # 출발점·목표점과 장애물 중심 사이 최소 거리 [m]
    # LiDAR
    num_beams = 36  # 10도 간격, 360도
    max_range = 3.0  # [m]
    # 보상
    rew_progress = 5.0  # 목표에 가까워진 거리 1m당
    rew_goal = 10.0
    rew_collision = -10.0
    rew_time = -0.01  # 스텝마다
    rew_proximity = -0.1  # 가장 가까운 장애물이 0.5m 안이면 가까울수록 감점


class AmrAvoidEnv(DirectRLEnv):
    """운동학 차동 구동 로봇이 LiDAR로 장애물을 피해 목표로 가는 과제."""

    cfg: AmrAvoidEnvCfg

    def __init__(self, cfg: AmrAvoidEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, k, dev = self.num_envs, cfg.num_obstacles, self.device
        self.pos = torch.zeros(n, 2, device=dev)  # 로봇 위치 (경기장 좌표)
        self.yaw = torch.zeros(n, device=dev)
        self.goal = torch.zeros(n, 2, device=dev)
        self.obs_c = torch.zeros(n, k, 2, device=dev)  # 장애물 중심
        self.obs_r = torch.zeros(n, k, device=dev)  # 장애물 반지름
        self.actions = torch.zeros(n, 2, device=dev)
        self.prev_dist = torch.zeros(n, device=dev)
        self.reached = torch.zeros(n, dtype=torch.bool, device=dev)
        self.collided = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_reached = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_collided = torch.zeros(n, dtype=torch.bool, device=dev)
        self.beam_angles = torch.arange(cfg.num_beams, device=dev) * (2 * math.pi / cfg.num_beams)
        self.lidar = torch.full((n, cfg.num_beams), cfg.max_range, device=dev)

    # --- 행동: 정책 출력 [-1, 1]을 속도로 바꿔 위치를 적분 ---
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clamp(-1.0, 1.0)

    def _apply_action(self) -> None:
        v = 0.5 * (self.actions[:, 0] + 1.0) * self.cfg.max_lin_vel
        w = self.actions[:, 1] * self.cfg.max_ang_vel
        dt = self.physics_dt
        self.yaw = torch.atan2(torch.sin(self.yaw + w * dt), torch.cos(self.yaw + w * dt))
        self.pos += torch.stack((torch.cos(self.yaw), torch.sin(self.yaw)), dim=1) * (v * dt).unsqueeze(1)

    # --- 센서: 광선과 원(장애물), 광선과 벽의 교차 거리 ---
    def _scan(self) -> torch.Tensor:
        ang = self.yaw.unsqueeze(1) + self.beam_angles.unsqueeze(0)  # (N, B)
        u = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1)  # (N, B, 2)
        d = self.obs_c - self.pos.unsqueeze(1)  # (N, K, 2)
        t = torch.einsum("nbi,nki->nbk", u, d)  # 광선 방향으로의 투영 길이
        perp2 = (d * d).sum(-1).unsqueeze(1) - t * t
        r2 = (self.obs_r * self.obs_r).unsqueeze(1)
        hit = t - torch.sqrt((r2 - perp2).clamp(min=0.0))
        hit = torch.where((perp2 < r2) & (hit > 0), hit, torch.full_like(hit, 1e6))
        ranges = hit.min(dim=2).values
        # 벽: x = ±L, y = ±L
        lim = self.cfg.arena_half
        for axis in range(2):
            comp = u[..., axis]
            p = self.pos[:, axis].unsqueeze(1)
            wall = torch.where(comp > 1e-6, (lim - p) / comp, torch.where(comp < -1e-6, (-lim - p) / comp, 1e6))
            ranges = torch.minimum(ranges, wall)
        return ranges.clamp(max=self.cfg.max_range)

    def _goal_polar(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self.goal - self.pos
        dist = torch.linalg.norm(delta, dim=1)
        bearing = torch.atan2(delta[:, 1], delta[:, 0]) - self.yaw
        return dist, torch.atan2(torch.sin(bearing), torch.cos(bearing))

    def _get_observations(self) -> dict:
        self.lidar = self._scan()
        dist, bearing = self._goal_polar()
        obs = torch.cat(
            (
                self.lidar / self.cfg.max_range,
                (dist / (2 * self.cfg.arena_half)).unsqueeze(1),
                torch.cos(bearing).unsqueeze(1),
                torch.sin(bearing).unsqueeze(1),
                self.actions,
            ),
            dim=1,
        )
        return {"policy": obs}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        gap = torch.linalg.norm(self.obs_c - self.pos.unsqueeze(1), dim=2) - self.obs_r  # 장애물 표면까지
        out = (self.pos.abs() > self.cfg.arena_half - self.cfg.robot_radius).any(dim=1)
        self.collided = (gap.min(dim=1).values < self.cfg.robot_radius) | out
        dist, _ = self._goal_polar()
        self.reached = (dist < self.cfg.goal_tolerance) & ~self.collided
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return self.collided | self.reached, time_out

    def _get_rewards(self) -> torch.Tensor:
        dist, _ = self._goal_polar()
        progress = self.prev_dist - dist
        self.prev_dist = dist
        nearest = self._scan().min(dim=1).values - self.cfg.robot_radius
        reward = (
            self.cfg.rew_progress * progress
            + self.cfg.rew_goal * self.reached.float()
            + self.cfg.rew_collision * self.collided.float()
            + self.cfg.rew_time
            + self.cfg.rew_proximity * ((0.5 - nearest).clamp(min=0.0) / 0.5)
        )
        return reward

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device)
        # 리셋 직전 결과를 학습 로그에 남깁니다 (성공 = 목표 도착)
        log = self.extras.setdefault("log", {})
        log["Metrics/success_rate"] = self.reached[env_ids].float().mean()
        log["Metrics/collision_rate"] = self.collided[env_ids].float().mean()
        self.last_reached[env_ids] = self.reached[env_ids]  # 평가 스크립트가 읽는 직전 에피소드 결과
        self.last_collided[env_ids] = self.collided[env_ids]
        super()._reset_idx(env_ids)

        m, k, lim, dev = len(env_ids), self.cfg.num_obstacles, self.cfg.arena_half, self.device
        side_y = lambda: (torch.rand(m, device=dev) * 2 - 1) * (lim - 1.0)  # noqa: E731
        start = torch.stack((torch.full((m,), -lim + 0.8, device=dev), side_y()), dim=1)
        goal = torch.stack((torch.full((m,), lim - 0.8, device=dev), side_y()), dim=1)
        # 장애물: 가운데 영역에 무작위 배치. 출발점·목표점에 너무 가까우면 다시 뽑고, 끝까지 안 되면 멀리 치웁니다
        centers = torch.zeros(m, k, 2, device=dev)
        valid = torch.zeros(m, k, dtype=torch.bool, device=dev)
        area = torch.tensor([lim - 1.2, lim - 0.5], device=dev)
        for _ in range(10):
            cand = (torch.rand(m, k, 2, device=dev) * 2 - 1) * area
            ok = (torch.linalg.norm(cand - start.unsqueeze(1), dim=2) > self.cfg.obstacle_clearance) & (
                torch.linalg.norm(cand - goal.unsqueeze(1), dim=2) > self.cfg.obstacle_clearance
            )
            take = ok & ~valid
            centers[take] = cand[take]
            valid |= ok
        centers[~valid] = 100.0
        lo, hi = self.cfg.obstacle_radius_range
        self.obs_c[env_ids] = centers
        self.obs_r[env_ids] = lo + torch.rand(m, k, device=self.device) * (hi - lo)
        self.pos[env_ids] = start
        self.goal[env_ids] = goal
        self.yaw[env_ids] = (torch.rand(m, device=self.device) * 2 - 1) * (math.pi / 2)
        self.actions[env_ids] = 0.0
        self.reached[env_ids] = False
        self.collided[env_ids] = False
        self.prev_dist[env_ids] = torch.linalg.norm(goal - start, dim=1)
