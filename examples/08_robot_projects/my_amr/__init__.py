"""08-2 자율이동로봇 장애물 회피 과제를 Gymnasium에 등록합니다.

이 패키지를 import하면 Tutorial-AMR-Avoid 과제가 등록됩니다.
isaaclab train에는 --external_callback my_amr.register 로 넘깁니다.
"""

import gymnasium as gym

TASK_ID = "Tutorial-AMR-Avoid"

if TASK_ID not in gym.registry:
    gym.register(
        id=TASK_ID,
        entry_point="my_amr.amr_env:AmrAvoidEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "my_amr.amr_env:AmrAvoidEnvCfg",
            "rsl_rl_cfg_entry_point": "my_amr.agent_cfg:AmrPPORunnerCfg",
        },
    )


def register():
    """isaaclab train의 --external_callback용 함수. 등록은 import 시점에 끝났으므로 할 일이 없습니다."""
    return None
