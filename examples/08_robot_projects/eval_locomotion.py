"""08-3, 08-4 속도 추종 보행 정책을 작업 성공률로 평가하기.

Isaac Lab 저장소 폴더에서 실행합니다.

    uv run python <이 파일 경로> --task Isaac-Velocity-Flat-UnitreeGo2 --checkpoint <결과 폴더>/model_299.pt
    # 평지에서 학습한 정책을 험지에서 평가 (높이 측정 관측을 끔)
    uv run python <이 파일 경로> --task Isaac-Velocity-Rough-UnitreeGo2 --checkpoint <평지 정책> \\
        env.observations.policy.height_scan=null

모든 환경에서 첫 에피소드(20초) 하나씩을 끝까지 실행하고 다음을 출력합니다.

- 넘어짐: 몸통이 땅에 닿아 에피소드가 일찍 끝난 비율
- 선속도 오차: 명령한 전후·좌우 속도와 실제 속도 차이의 평균 (m/s)
- 각속도 오차: 명령한 회전 속도와 실제 회전 속도 차이의 평균 (rad/s)
- 과제 기준: 과제가 학습 로그에 Metrics/success_rate로 남기는 정의. 에피소드 평균 오차가
  선속도 0.5m/s, 각속도 0.4rad/s 미만이면 성공 (넘어져 일찍 끝나도 그때까지의 오차로 판정)
- 성공률: 과제 기준을 만족하면서 넘어지지 않고 20초를 끝까지 걸은 비율 (이 책의 기준)
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="보행 정책을 넘어짐과 속도 추종으로 평가")
parser.add_argument("--task", required=True, help="과제 이름 (예: Isaac-Velocity-Flat-UnitreeGo2)")
parser.add_argument("--checkpoint", required=True, help="RSL-RL 체크포인트 경로")
parser.add_argument("--agent_task", default=None, help="정책 설정을 가져올 과제 (기본: --task와 같음)")
parser.add_argument("--num_envs", type=int, default=1024, help="평가할 환경 수")
parser.add_argument("--seed", type=int, default=7, help="평가용 난수 시드")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def evaluate(base, step, name):
    """step()은 한 스텝을 진행하고 (끝남, 시간 초과) 텐서를 돌려주는 함수입니다."""
    n, device = base.num_envs, base.device
    robot = base.scene["robot"]
    active = torch.ones(n, dtype=torch.bool, device=device)
    fell = torch.zeros(n, dtype=torch.bool, device=device)
    lin_err = torch.zeros(n, device=device)
    ang_err = torch.zeros(n, device=device)
    count = torch.zeros(n, device=device)
    with torch.inference_mode():
        for _ in range(int(base.max_episode_length)):
            command = base.command_manager.get_command("base_velocity").clone()  # 이번 스텝에 따를 명령
            done, timeout = step()
            alive = active & ~done  # 이번 스텝에 끝난 환경은 이미 리셋되었으므로 측정하지 않음
            v = robot.data.root_lin_vel_b.torch[:, :2]
            w = robot.data.root_ang_vel_b.torch[:, 2]
            lin_err += torch.linalg.norm(command[:, :2] - v, dim=1) * alive
            ang_err += (command[:, 2] - w).abs() * alive
            count += alive
            fell |= active & done & ~timeout
            active = alive
    lin_mean = lin_err / count.clamp(min=1)
    ang_mean = ang_err / count.clamp(min=1)
    cmd_cfg = base.command_manager.get_term("base_velocity").cfg
    task_ok = (lin_mean < cmd_cfg.vel_xy_success_threshold) & (ang_mean < cmd_cfg.vel_yaw_success_threshold)
    success = task_ok & ~fell
    rate = lambda x: x.float().mean().item()  # noqa: E731
    print(f"[평가] 환경 {n}개, 평가 시드 {args_cli.seed}, 에피소드 {base.max_episode_length_s:.0f}초")
    print("[평가] 대상 | 넘어짐 | 선속도 오차(m/s) | 각속도 오차(rad/s) | 과제 기준 | 성공률")
    print(
        f"[평가] {name} | {rate(fell):.3f} | {lin_mean.mean().item():.3f} | {ang_mean.mean().item():.3f}"
        f" | {rate(task_ok):.3f} | {rate(success):.3f}",
        flush=True,
    )



def main():
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
    env_cfg.play_mode()  # isaaclab play와 같은 평가용 설정 (밀기 이벤트 끔, 지형 난이도 무작위 배치)
    env_cfg.scene.num_envs = args_cli.num_envs  # play_mode()가 환경 수를 줄이므로 다시 지정
    env_cfg.seed = args_cli.seed
    agent_cfg = load_cfg_from_registry(args_cli.agent_task or args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = getattr(agent_cfg, "default", agent_cfg)  # 프리셋 묶음(PresetCfg)이면 기본 설정을 고름
    agent_cfg.device = args_cli.device or agent_cfg.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(instantiate(env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        torch.manual_seed(args_cli.seed)
        env.unwrapped.reset()
        state = {"obs": env.get_observations()}

        def step():
            state["obs"], _, dones, extras = env.step(policy(state["obs"]))
            return dones.bool(), extras["time_outs"].bool()

        name = f"{args_cli.task} " + "/".join(args_cli.checkpoint.rsplit("/", 2)[-2:])
        # 결과는 시뮬레이션을 닫기 전에 출력합니다 (닫는 순간 프로세스가 끝날 수 있음)
        evaluate(env.unwrapped, step, name)
        env.close()


if __name__ == "__main__":
    main()
