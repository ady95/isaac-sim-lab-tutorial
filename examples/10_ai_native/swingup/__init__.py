"""10-2 막대 들어 올리기(swing-up) 과제를 등록합니다. 보상 버전마다 과제 이름이 하나씩 있습니다.

isaaclab train에는 --external_callback swingup.register 로 넘깁니다.
"""

import gymnasium as gym

for _version in ("V1", "V2", "V3"):
    _id = f"Tutorial-Cartpole-Swingup-{_version}"
    if _id not in gym.registry:
        gym.register(
            id=_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"swingup.env_cfg:Swingup{_version}EnvCfg",
                "rsl_rl_cfg_entry_point": "swingup.agent_cfg:SwingupPPORunnerCfg",
            },
        )


def register():
    """isaaclab train의 --external_callback용 함수. 등록은 import 시점에 끝났으므로 할 일이 없습니다."""
    return None
