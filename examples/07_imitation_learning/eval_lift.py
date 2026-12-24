"""07-5 큐브 들어 올리기(Lift) 과제에서 강화학습 정책과 상태 기계를 같은 기준으로 평가하기.

Isaac Lab 저장소 폴더에서 실행합니다.

    # 강화학습 정책 (RSL-RL 체크포인트)
    uv run python <이 파일 경로> --checkpoint <결과 폴더>/model_1499.pt
    # 공식 예제의 상태 기계 (scripts/environments/state_machine/lift_cube_sm.py)
    uv run python <이 파일 경로> --state_machine
    # 영상 녹화 (평가 대신, Isaac Sim 필요)
    uv run --extra isaacsim --extra video python <이 파일 경로> --state_machine --num_envs 4 \\
        --record_dir <영상 폴더> --viz kit

모든 환경에서 첫 에피소드(5초) 하나씩을 끝까지 실행하고 다음을 출력합니다.

- 들어 올림: 큐브 중심을 10cm 넘게 한 번이라도 들어 올린 비율. 큐브는 처음에 5.5cm 높이에서
  떨어져 테이블에 놓이므로, 과제의 4cm 기준으로는 시작 직후에도 들린 것으로 잡힙니다
- 성공률: 큐브를 4cm 넘게 들어 올린 채 목표 위치 5cm 안에 한 번이라도 들어온 비율
  (과제의 보상 항목 object_goal_distance가 Metrics/success_rate로 기록하는 정의와 같음)
- 유지율: 에피소드가 끝날 때도 그 조건을 만족하는 비율
- 낙하율: 큐브가 테이블 아래로 떨어져 에피소드가 일찍 끝난 비율
- 성공까지 걸린 시간: 성공한 환경의 평균 (초)
"""

import argparse
import importlib.util
import os

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="Lift 과제에서 강화학습 정책과 상태 기계 평가")
parser.add_argument("--checkpoint", default=None, help="RSL-RL model_N.pt 경로")
parser.add_argument("--state_machine", action="store_true", help="공식 예제의 상태 기계로 평가")
parser.add_argument("--num_envs", type=int, default=1024, help="평가할 환경 수")
parser.add_argument("--seed", type=int, default=7, help="평가용 난수 시드")
parser.add_argument("--success_threshold", type=float, default=0.05, help="목표까지 거리 기준 (m)")
parser.add_argument("--minimal_height", type=float, default=0.04, help="성공 판정에 쓰는 최소 높이 (m)")
parser.add_argument("--lift_height", type=float, default=0.10, help="들어 올림 비율에 쓰는 높이 (m)")
parser.add_argument("--record_dir", default=None, help="지정하면 평가 대신 같은 조건을 영상으로 녹화할 폴더 (--viz kit 필요)")
parser.add_argument("--record_steps", type=int, default=500, help="녹화할 제어 스텝 수 (1스텝 = 20ms)")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()
if args_cli.record_dir:
    args_cli.enable_cameras = True  # Kit 화면을 영상으로 저장하려면 렌더링 확장이 필요합니다

import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def goal_reached(base):
    """환경마다 (큐브가 들어 올려졌는지, 들어 올려진 채 목표 5cm 안에 있는지)를 판정합니다."""
    robot, obj = base.scene["robot"], base.scene["object"]
    command = base.command_manager.get_command("object_pose")
    goal_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
    pos_w = obj.data.root_pos_w.torch
    near = torch.linalg.norm(goal_w - pos_w, dim=1) < args_cli.success_threshold
    return pos_w[:, 2] > args_cli.lift_height, (pos_w[:, 2] > args_cli.minimal_height) & near


def add_recorder(cfg):
    """녹화 모드: 화면(visualizer)을 영상으로 저장하도록 환경 설정에 녹화기를 붙입니다."""
    if args_cli.record_dir:
        from isaaclab.envs import VideoRecorderCfg

        cfg.video_recorders = [VideoRecorderCfg(output_dir=args_cli.record_dir, video_length=args_cli.record_steps)]


def record(step):
    """평가 없이 record_steps만큼 실행합니다. 영상은 녹화기가 저장합니다."""
    with torch.inference_mode():
        for _ in range(args_cli.record_steps + 1):
            step()
    print(f"[녹화] {args_cli.record_steps}스텝 저장: {args_cli.record_dir}", flush=True)


def evaluate(base, step, name):
    """step()은 한 스텝을 진행하고 (끝남, 시간 초과) 텐서를 돌려주는 함수입니다."""
    n = base.num_envs
    active = torch.ones(n, dtype=torch.bool, device=base.device)
    lifted_any = torch.zeros(n, dtype=torch.bool, device=base.device)
    reached = torch.zeros(n, dtype=torch.bool, device=base.device)
    held = torch.zeros(n, dtype=torch.bool, device=base.device)
    dropped = torch.zeros(n, dtype=torch.bool, device=base.device)
    first = torch.full((n,), float("nan"), device=base.device)
    with torch.inference_mode():
        for t in range(int(base.max_episode_length)):
            done, timeout = step()
            alive = active & ~done  # 이번 스텝에 끝난 환경은 이미 리셋되었으므로 측정하지 않음
            lifted, ok = goal_reached(base)
            lifted_any |= lifted & alive
            ok = ok & alive
            first = torch.where(ok & ~reached, torch.full_like(first, (t + 1) * base.step_dt), first)
            reached |= ok
            held = torch.where(alive, ok, held)
            dropped |= active & done & ~timeout
            active = alive
    held = held & ~dropped
    rate = lambda x: x.float().mean().item()  # noqa: E731
    t_mean = first[reached].mean().item() if reached.any() else float("nan")
    print(f"[평가] 환경 {n}개, 평가 시드 {args_cli.seed}")
    print("[평가] 대상 | 들어 올림 | 성공률 | 유지율 | 낙하율 | 성공까지 평균 시간(s)")
    print(
        f"[평가] {name} | {rate(lifted_any):.3f} | {rate(reached):.3f} | {rate(held):.3f} | {rate(dropped):.3f}"
        f" | {t_mean:.2f}",
        flush=True,
    )


def run_rl():
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    task = "IsaacContrib-Lift-Cube-Franka"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
    env_cfg.seed = args_cli.seed
    add_recorder(env_cfg)
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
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

        if args_cli.record_dir:
            record(step)
        else:
            evaluate(env.unwrapped, step, f"{task} " + "/".join(args_cli.checkpoint.rsplit("/", 2)[-2:]))
        env.close()


def run_state_machine():
    # 공식 예제 스크립트에서 상태 기계 클래스만 가져옵니다 (main()은 실행하지 않음)
    path = os.path.join("scripts", "environments", "state_machine", "lift_cube_sm.py")
    spec = importlib.util.spec_from_file_location("lift_cube_sm", path)
    sm_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm_module)

    task = "IsaacContrib-Lift-Cube-Franka-IK-Abs"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
    env_cfg.seed = args_cli.seed
    add_recorder(env_cfg)
    with launch_simulation(env_cfg, args_cli):
        base = instantiate(env_cfg)
        torch.manual_seed(args_cli.seed)
        base.reset()
        n, device = base.num_envs, base.device
        actions = torch.zeros(base.action_manager.action.shape, device=device)
        actions[:, 3] = 1.0
        down = torch.zeros((n, 4), device=device)
        down[:, 1] = 1.0  # 집게가 아래를 향하는 자세
        sm = sm_module.PickAndLiftSm(env_cfg.sim.dt * env_cfg.decimation, n, device, position_threshold=0.01)

        def step():
            nonlocal actions
            _, _, terminated, truncated, _ = base.step(actions)
            done = terminated | truncated
            ee = base.scene["ee_frame"].data
            ee_pos = ee.target_pos_w.torch[..., 0, :] - base.scene.env_origins
            ee_quat = ee.target_quat_w.torch[..., 0, :]
            obj_pos = base.scene["object"].data.root_pos_w.torch - base.scene.env_origins
            goal_pos = base.command_manager.get_command("object_pose")[..., :3]
            actions = sm.compute(
                torch.cat([ee_pos, ee_quat], dim=-1),
                torch.cat([obj_pos, down], dim=-1),
                torch.cat([goal_pos, down], dim=-1),
            )
            if done.any():
                sm.reset_idx(done.nonzero(as_tuple=False).squeeze(-1))
            return done, truncated

        if args_cli.record_dir:
            record(step)
        else:
            evaluate(base, step, f"{task} 상태 기계")
        base.close()


if __name__ == "__main__":
    if args_cli.state_machine == (args_cli.checkpoint is not None):
        raise SystemExit("--checkpoint와 --state_machine 중 하나만 지정하세요.")
    # 결과는 시뮬레이션을 닫기 전에 evaluate()에서 출력합니다 (닫는 순간 프로세스가 끝날 수 있음)
    run_state_machine() if args_cli.state_machine else run_rl()
