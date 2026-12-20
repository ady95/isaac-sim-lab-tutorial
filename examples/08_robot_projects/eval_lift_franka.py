"""08-1 Franka 물체 집어 옮기기(Isaac-Lift-Franka) 정책을 작업 성공률로 평가하기.

Isaac Lab 저장소 폴더에서 실행합니다.

    uv run python <이 파일 경로> --checkpoint <체크포인트 경로>
    # 물체를 손에 쥔 채 시작하는 경우 없이, 모두 테이블 위에서 시작
    uv run python <이 파일 경로> --checkpoint <체크포인트 경로> --table_only

성공은 과제의 보상 항목 success가 기록하는 정의를 그대로 씁니다.
집게 두 손가락이 물체에 닿은 채로 물체 중심이 목표 위치 5cm 안에 한 번이라도 들어오면 성공입니다.
모든 환경에서 첫 에피소드(12초) 하나씩을 끝까지 실행하고 성공률, 조기 종료율, 성공까지 걸린 평균 시간을 출력합니다.
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="Isaac-Lift-Franka 정책을 성공률로 평가")
parser.add_argument("--task", default="Isaac-Lift-Franka", help="과제 이름")
parser.add_argument("--checkpoint", required=True, help="RSL-RL 체크포인트 경로")
parser.add_argument("--num_envs", type=int, default=1024, help="평가할 환경 수")
parser.add_argument("--seed", type=int, default=7, help="평가용 난수 시드")
parser.add_argument("--table_only", action="store_true", help="모든 에피소드를 테이블 위 물체에서 시작")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def evaluate(base, step, name):
    n, device = base.num_envs, base.device
    success_term = base.reward_manager.get_term_cfg("success").func  # 성공 여부를 기억하는 보상 항목
    active = torch.ones(n, dtype=torch.bool, device=device)
    reached = torch.zeros(n, dtype=torch.bool, device=device)
    early = torch.zeros(n, dtype=torch.bool, device=device)
    first = torch.full((n,), float("nan"), device=device)
    with torch.inference_mode():
        for t in range(int(base.max_episode_length)):
            done, timeout = step()
            alive = active & ~done  # 이번 스텝에 끝난 환경은 이미 리셋되었으므로 측정하지 않음
            ok = success_term.succeeded & alive
            first = torch.where(ok & ~reached, torch.full_like(first, (t + 1) * base.step_dt), first)
            reached |= ok
            early |= active & done & ~timeout
            active = alive
    rate = lambda x: x.float().mean().item()  # noqa: E731
    t_mean = first[reached].mean().item() if reached.any() else float("nan")
    start = "테이블에서만 시작" if args_cli.table_only else "기본 시작 분포"
    print(f"[평가] 환경 {n}개, 평가 시드 {args_cli.seed}, 에피소드 {base.max_episode_length_s:.0f}초, {start}")
    print("[평가] 대상 | 성공률 | 조기 종료 | 성공까지 평균 시간(s)")
    print(f"[평가] {name} | {rate(reached):.3f} | {rate(early):.3f} | {t_mean:.2f}", flush=True)


def main():
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    overrides = list(hydra_overrides)
    if args_cli.table_only:
        # 과제 설명에 나온 방법: 물체를 손에 쥔 채 시작하는 확률을 0으로
        overrides.append("env.events.conditional_reset.params.terms.reset_object_to_target.params.probability=0")
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=overrides)
    env_cfg.play_mode()  # isaaclab play와 같은 평가용 설정
    env_cfg.scene.num_envs = args_cli.num_envs  # play_mode()가 환경 수를 줄이므로 다시 지정
    env_cfg.seed = args_cli.seed
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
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
        evaluate(env.unwrapped, step, name)
        env.close()


if __name__ == "__main__":
    main()
