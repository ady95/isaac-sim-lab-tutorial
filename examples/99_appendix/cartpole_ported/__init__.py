"""부록 B 2.x CartPole을 3.0으로 옮긴 과제 등록."""

import gymnasium as gym


def register():
    """isaaclab의 --external_callback이 부르는 함수. 등록은 import할 때 끝나 있습니다."""


gym.register(
    id="Tutorial-Cartpole-Ported",
    entry_point=f"{__name__}.cartpole_env:CartpoleEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cartpole_env:CartpoleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:CartpolePPORunnerCfg",
    },
)
