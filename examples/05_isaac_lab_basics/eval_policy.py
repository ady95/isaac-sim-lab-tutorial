"""05-6 학습된 정책을 같은 조건으로 평가하기 (다른 물리 백엔드 포함).

Isaac Lab 저장소 폴더에서 실행합니다. 정책 파일은 `isaaclab play`가 결과 폴더의
exported/ 아래에 내보낸 policy.pt를 씁니다.

    uv run python <이 파일 경로> --task Isaac-Ant --policy <결과 폴더>/exported/policy.pt physics=newton_mjwarp

끝에 붙인 key=value 인자(예: physics=isaacsim_physx)는 과제 설정으로 전달됩니다.
모든 환경에서 첫 번째 에피소드 하나씩을 끝까지 실행하고 다음 세 가지를 출력합니다.

- 넘어지지 않고 에피소드를 마친 환경의 비율
- 평균 에피소드 길이(초)
- 평균 전진 속도(m/s, 월드 x축 방향)
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="학습된 정책을 같은 조건으로 평가하기")
parser.add_argument("--task", default="Isaac-Ant", help="과제 이름")
parser.add_argument("--policy", required=True, help="exported/policy.pt 경로")
parser.add_argument("--num_envs", type=int, default=1024, help="평가할 환경 수")
parser.add_argument("--seed", type=int, default=7, help="평가용 난수 시드")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides
    )
    env_cfg.seed = args_cli.seed
    with launch_simulation(env_cfg, args_cli):
        env = instantiate(env_cfg)
        robot = env.scene["robot"]
        policy = torch.jit.load(args_cli.policy, map_location=env.device)
        policy.eval()

        n = env.num_envs
        steps = int(env.max_episode_length)
        active = torch.ones(n, dtype=torch.bool, device=env.device)  # 첫 에피소드가 진행 중인 환경
        fell = torch.zeros(n, dtype=torch.bool, device=env.device)  # 시간 초과 전에 끝난 환경
        ep_len = torch.full((n,), steps, dtype=torch.float32, device=env.device)
        speed_sum = torch.zeros(n, device=env.device)

        obs, _ = env.reset()
        with torch.inference_mode():
            for t in range(steps):
                obs, _, terminated, truncated, _ = env.step(policy(obs["policy"]))
                done = (terminated | truncated) & active
                vx = robot.data.root_lin_vel_w.torch[:, 0]
                speed_sum += torch.where(active & ~done, vx, torch.zeros_like(vx))
                fell |= terminated & active
                ep_len[done] = t + 1
                active &= ~done

        survived = 1.0 - fell.float().mean().item()
        mean_len = (ep_len.mean() * env.step_dt).item()
        mean_speed = (speed_sum / ep_len).mean().item()
        print(f"[평가] 과제 {args_cli.task}, 환경 {n}개, 에피소드 최대 {steps}스텝 ({steps * env.step_dt:.1f}초)")
        print(f"[평가] 넘어지지 않은 비율: {survived:.3f}")
        print(f"[평가] 평균 에피소드 길이: {mean_len:.2f}초")
        print(f"[평가] 평균 전진 속도: {mean_speed:+.3f}m/s")

        env.close()


if __name__ == "__main__":
    main()
