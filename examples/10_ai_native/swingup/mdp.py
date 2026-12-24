"""10-2 막대 들어 올리기 과제의 관측, 보상, 성공 지표."""

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def _joint(env, asset_cfg: SceneEntityCfg):
    data = env.scene[asset_cfg.name].data
    i = asset_cfg.joint_ids[0]
    return data.joint_pos.torch[:, i], data.joint_vel.torch[:, i]


def pole_sin_cos(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """막대 각도를 sin, cos로 바꿔 한 바퀴 돌아도 끊기지 않는 관측을 만듭니다."""
    q, _ = _joint(env, asset_cfg)
    return torch.stack([torch.sin(q), torch.cos(q)], dim=1)


def pole_height(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """막대 끝의 높이 (매달림 -1, 직립 +1)."""
    q, _ = _joint(env, asset_cfg)
    return torch.cos(q)


class cart_out_with_metric(ManagerTermBase):
    """종료 조건: 카트가 레일 밖으로 나감. 같은 항에서 성공 지표도 기록합니다 (이유는 06-4 참고).

    성공: 시간 초과로 끝났고, 마지막 1초 동안 막대가 계속 ±upright_limit(rad) 안에 있었음.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._need = int(round(1.0 / env.step_dt))

    def __call__(self, env, bounds, upright_limit: float, cart_cfg: SceneEntityCfg, pole_cfg: SceneEntityCfg):
        q, _ = _joint(env, pole_cfg)
        upright = torch.atan2(torch.sin(q), torch.cos(q)).abs() < upright_limit
        self._count[:] = torch.where(upright, self._count + 1, 0)
        x, _ = _joint(env, cart_cfg)
        return (x < bounds[0]) | (x > bounds[1])

    def reset(self, env_ids: torch.Tensor) -> None:
        timed_out = self._env.termination_manager.time_outs[env_ids]
        success = timed_out & (self._count[env_ids] >= self._need)
        self._env.extras.setdefault("log", {})["Metrics/success_rate"] = success.float().mean()
        self._count[env_ids] = 0
