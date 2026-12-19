"""05-4 병렬 환경의 상태를 텐서로 읽고 쓰기.

Isaac Lab 저장소 폴더에서 실행합니다.

    uv run python <이 파일 경로> --num_envs 1024 physics=newton_mjwarp

끝에 붙인 key=value 인자(예: physics=isaacsim_physx)는 과제 설정으로 전달됩니다.
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="병렬 환경의 상태를 텐서로 읽고 쓰기")
parser.add_argument("--num_envs", type=int, default=1024, help="병렬 환경 수")
parser.add_argument("--steps", type=int, default=300, help="속도 측정에 쓸 환경 스텝 수")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import time  # noqa: E402

import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    env_cfg = parse_env_cfg(
        "Isaac-Cartpole", device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides
    )
    with launch_simulation(env_cfg, args_cli):
        env = instantiate(env_cfg)
        robot = env.scene["robot"]
        obs, _ = env.reset()

        # 1. 읽기: 모든 환경의 관절 상태가 텐서 하나에 들어 있다
        joint_pos = robot.data.joint_pos.torch
        print("[1] 관절 이름       :", robot.joint_names)
        print("[1] joint_pos       :", tuple(joint_pos.shape), joint_pos.dtype, joint_pos.device)
        print("[1] 관측 obs[policy]:", tuple(obs["policy"].shape))
        print("[1] 행동            :", tuple(env.action_manager.action.shape))

        pole = joint_pos[:, 1]
        print(f"[1] 막대 각도(rad)  : 평균 {pole.mean().item():+.3f}, 최소 {pole.min().item():+.3f}, 최대 {pole.max().item():+.3f}")

        # 2. 쓰기: 짝수 번째 환경만 골라 막대를 똑바로 세운다
        env_ids = torch.arange(0, env.num_envs, 2, device=env.device)
        pos = robot.data.default_joint_pos.torch[env_ids].clone()
        vel = robot.data.default_joint_vel.torch[env_ids].clone()
        robot.write_joint_position_to_sim_index(position=pos, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=vel, env_ids=env_ids)

        pole = robot.data.joint_pos.torch[:, 1]
        print(f"[2] 쓴 뒤 짝수 환경 막대 각도 최대 절댓값: {pole[0::2].abs().max().item():.3f}")
        print(f"[2] 쓴 뒤 홀수 환경 막대 각도 최대 절댓값: {pole[1::2].abs().max().item():.3f}")

        # 3. 한 번의 step이 모든 환경을 동시에 진행시킨다
        with torch.inference_mode():
            actions = torch.zeros_like(env.action_manager.action)
            obs, rew, terminated, truncated, _ = env.step(actions)
            print("[3] 보상            :", tuple(rew.shape))
            print("[3] 종료 플래그     :", tuple(terminated.shape), tuple(truncated.shape))

            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args_cli.steps):
                actions = 2.0 * torch.rand_like(env.action_manager.action) - 1.0
                env.step(actions)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

        total = env.num_envs * args_cli.steps
        print(f"[3] {env.num_envs}개 환경 x {args_cli.steps}스텝 = {total:,}스텝, {elapsed:.2f}초, 초당 {total / elapsed:,.0f}스텝")
        free, total = torch.cuda.mem_get_info()
        print(f"[3] GPU 메모리 사용량(다른 프로세스 포함): {(total - free) / 2**20:,.0f}MiB")

        env.close()


if __name__ == "__main__":
    main()
