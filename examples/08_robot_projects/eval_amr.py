"""08-2 장애물 회피: 강화학습 정책과 인공 퍼텐셜 필드(전통 방식)를 같은 조건에서 평가하기.

Isaac Lab 저장소 폴더에서, 이 폴더를 PYTHONPATH에 넣고 실행합니다.

    uv run python <이 파일 경로> --checkpoint <결과 폴더>/model_499.pt
    uv run python <이 파일 경로> --planner apf
    # 경로 그림 저장 (환경 4개)
    uv run python <이 파일 경로> --planner apf --plot apf.png

모든 환경에서 첫 에피소드(30초) 하나씩을 끝까지 실행하고 도착률(성공률), 충돌률, 시간 초과율,
도착까지 걸린 평균 시간, 경로 길이 비(실제 이동 거리 / 출발-목표 직선거리)를 출력합니다.
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="장애물 회피 정책과 퍼텐셜 필드 평가")
parser.add_argument("--checkpoint", default=None, help="RSL-RL 체크포인트 경로")
parser.add_argument("--planner", choices=["apf"], default=None, help="전통 방식: 인공 퍼텐셜 필드")
parser.add_argument("--num_envs", type=int, default=1024, help="평가할 환경 수")
parser.add_argument("--seed", type=int, default=7, help="평가용 난수 시드")
parser.add_argument("--influence", type=float, default=1.0, help="퍼텐셜 필드: 척력이 작용하는 거리 (m)")
parser.add_argument("--k_rep", type=float, default=0.6, help="퍼텐셜 필드: 척력 세기")
parser.add_argument("--plot", default=None, help="환경 4개의 경로를 그린 PNG 경로")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import my_amr  # noqa: E402, F401  (Tutorial-AMR-Avoid 등록)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Tutorial-AMR-Avoid"


def apf_action(env, influence, k_rep, k_turn=2.0):
    """인공 퍼텐셜 필드: 목표 쪽 인력 + 가까운 LiDAR 빔의 척력으로 진행 방향을 정합니다."""
    dist, bearing = env._goal_polar()
    attract = torch.stack((torch.cos(bearing), torch.sin(bearing)), dim=1)
    r = env.lidar - env.cfg.robot_radius
    push = (1.0 / r.clamp(min=0.05) - 1.0 / influence).clamp(min=0.0) * (r < influence)
    beams = torch.stack((torch.cos(env.beam_angles), torch.sin(env.beam_angles)), dim=1)  # (B, 2)
    repulse = -k_rep * push @ beams
    direction = attract + repulse
    heading = torch.atan2(direction[:, 1], direction[:, 0])
    w = (k_turn * heading).clamp(-env.cfg.max_ang_vel, env.cfg.max_ang_vel)
    front = env.lidar[:, (env.beam_angles < 0.5) | (env.beam_angles > 2 * torch.pi - 0.5)].min(dim=1).values
    v = env.cfg.max_lin_vel * torch.cos(heading).clamp(min=0.0) * ((front - 0.3) / 1.0).clamp(0.0, 1.0)
    return torch.stack((2.0 * v / env.cfg.max_lin_vel - 1.0, w / env.cfg.max_ang_vel), dim=1)


def evaluate(env, step, name):
    n, dev = env.num_envs, env.device
    active = torch.ones(n, dtype=torch.bool, device=dev)
    reached = torch.zeros(n, dtype=torch.bool, device=dev)
    collided = torch.zeros(n, dtype=torch.bool, device=dev)
    t_goal = torch.full((n,), float("nan"), device=dev)
    path = torch.zeros(n, device=dev)
    straight = torch.linalg.norm(env.goal - env.pos, dim=1)
    traj = [[] for _ in range(4)]
    scene = (env.obs_c[:4].cpu().clone(), env.obs_r[:4].cpu().clone(), env.goal[:4].cpu().clone())
    with torch.inference_mode():
        for t in range(int(env.max_episode_length)):
            before = env.pos.clone()
            for i in range(4):
                if active[i]:
                    traj[i].append(env.pos[i].cpu().tolist())
            done = step()
            moved = torch.linalg.norm(env.pos - before, dim=1)
            # 끝난 환경은 이미 리셋되었으므로 리셋 직전 결과(last_reached, last_collided)를 읽습니다
            path += torch.where(active & ~done, moved, torch.zeros_like(moved))
            newly = active & done
            reached |= newly & env.last_reached
            collided |= newly & env.last_collided
            t_goal = torch.where(newly & env.last_reached, torch.full_like(t_goal, (t + 1) * env.step_dt), t_goal)
            active = active & ~done
    timeout = ~reached & ~collided
    rate = lambda x: x.float().mean().item()  # noqa: E731
    ratio = (path[reached] / straight[reached]).mean().item() if reached.any() else float("nan")
    print(f"[평가] 환경 {n}개, 평가 시드 {args_cli.seed}, 에피소드 {env.max_episode_length_s:.0f}초")
    print("[평가] 대상 | 도착(성공률) | 충돌 | 시간 초과 | 도착까지 평균 시간(s) | 경로 길이 비")
    t_mean = t_goal[reached].mean().item() if reached.any() else float("nan")
    print(
        f"[평가] {name} | {rate(reached):.3f} | {rate(collided):.3f} | {rate(timeout):.3f} | {t_mean:.2f} | {ratio:.2f}",
        flush=True,
    )
    if args_cli.plot:
        save_plot(traj, scene, reached[:4].tolist(), collided[:4].tolist(), name)


def save_plot(traj, scene, reached, collided, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"]  # 한글 제목용
    centers, radii, goals = scene
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for i, ax in enumerate(axes):
        for c, r in zip(centers[i], radii[i]):
            ax.add_patch(plt.Circle(c.tolist(), r.item(), color="0.55"))
        xy = torch.tensor(traj[i])
        ax.plot(xy[:, 0], xy[:, 1], "-", color="tab:blue", lw=2)
        ax.plot(xy[0, 0], xy[0, 1], "o", color="tab:green", ms=8)
        ax.plot(goals[i][0], goals[i][1], "*", color="tab:red", ms=14)
        result = "도착" if reached[i] else ("충돌" if collided[i] else "시간 초과")
        ax.set_title(f"환경 {i}: {result}")
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(args_cli.plot, dpi=110)
    print(f"[그림] {args_cli.plot}", flush=True)


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
    env_cfg.seed = args_cli.seed
    with launch_simulation(env_cfg, args_cli):
        if args_cli.checkpoint:
            from isaaclab_rl.rsl_rl import (
                RslRlVecEnvWrapper,
                check_rsl_rl_version,
                create_rsl_rl_runner,
                handle_deprecated_rsl_rl_cfg,
            )
            from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

            agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
            agent_cfg.device = args_cli.device or agent_cfg.device
            agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
            wrapped = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
            runner = create_rsl_rl_runner(wrapped, agent_cfg)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=wrapped.unwrapped.device)
            torch.manual_seed(args_cli.seed)
            wrapped.unwrapped.reset()
            state = {"obs": wrapped.get_observations()}

            def step():
                state["obs"], _, dones, _ = wrapped.step(policy(state["obs"]))
                return dones.bool()

            env, name = wrapped.unwrapped, "PPO " + "/".join(args_cli.checkpoint.rsplit("/", 2)[-2:])
        else:
            env = gym.make(TASK, cfg=env_cfg).unwrapped
            torch.manual_seed(args_cli.seed)
            env.reset()

            def step():
                _, _, terminated, truncated, _ = env.step(apf_action(env, args_cli.influence, args_cli.k_rep))
                return terminated | truncated

            name = f"인공 퍼텐셜 필드 (influence {args_cli.influence}, k_rep {args_cli.k_rep})"
        # 결과는 시뮬레이션을 닫기 전에 출력합니다
        evaluate(env, step, name)
        env.close()


if __name__ == "__main__":
    if (args_cli.checkpoint is None) == (args_cli.planner is None):
        raise SystemExit("--checkpoint와 --planner 중 하나만 지정하세요.")
    main()
