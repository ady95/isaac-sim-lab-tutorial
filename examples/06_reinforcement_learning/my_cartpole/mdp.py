"""06-4 직접 만든 CartPole 과제의 종료 조건과 성공 지표."""

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def pole_angle(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """막대 관절 각도를 -pi~pi로 접어 돌려줍니다. 한 바퀴 돈 막대도 기울기로 읽기 위해서입니다."""
    q = env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids[0]]
    return torch.atan2(torch.sin(q), torch.cos(q))


class pole_fallen(ManagerTermBase):
    """종료 조건: 막대가 limit(rad)보다 기울면 에피소드를 끝냅니다.

    같은 항에서 성공 지표도 기록합니다. 시간 초과로 끝났고, 그 순간 막대가 upright_limit(rad)
    안에 서 있던 에피소드를 성공으로 셉니다.
    - 보상 항으로 만들면 안 됩니다. 보상 매니저는 가중치가 0인 항을 계산하지 않고 건너뜁니다.
    - 리셋 때 각도를 읽으면 안 됩니다. 리셋 이벤트가 매니저의 reset()보다 먼저 관절을 초기화합니다.
    그래서 매 스텝 계산되는 종료 항에서 직립 여부를 저장해 두고, reset()에서 그 값을 씁니다.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._upright = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, limit: float, upright_limit: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        angle = pole_angle(env, asset_cfg).abs()
        self._upright[:] = angle < upright_limit
        return angle > limit

    def reset(self, env_ids: torch.Tensor) -> None:
        timed_out = self._env.termination_manager.time_outs[env_ids]
        success = timed_out & self._upright[env_ids]
        self._env.extras.setdefault("log", {})["Metrics/success_rate"] = success.float().mean()
