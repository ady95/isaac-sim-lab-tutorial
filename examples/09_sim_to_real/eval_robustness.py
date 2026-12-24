"""09-2, 09-4 보행 정책을 학습 때와 다른 조건에서 평가하기.

Isaac Lab 저장소 폴더에서 실행합니다. 한 번에 한 조건을 평가합니다.

    uv run python <이 파일 경로> --task Isaac-Velocity-Flat-UnitreeGo2 --checkpoint <결과 폴더>/model_999.pt \\
        --friction 0.3
    # 다른 물리 엔진에서 평가 (Sim-to-Sim). 관절 순서를 학습한 엔진에 맞춥니다
    uv run --extra isaacsim python <이 파일 경로> --task ... --checkpoint ... physics=isaacsim_physx \\
        env.scene.robot.joint_ordering=mjwarp env.scene.robot.body_ordering=mjwarp
    # 영상 녹화 (평가 대신, 같은 조건. Isaac Sim 필요)
    uv run --extra isaacsim --extra video python <이 파일 경로> --task ... --checkpoint ... --friction 0.2 \\
        --num_envs 16 --record_dir <영상 폴더> --viz kit

기준 조건은 마찰 1.0, 몸통 질량 1.0배, 무게중심 이동 없음, 관측 잡음 없음, 지연 없음, 밀기 없음입니다.
성공률의 정의는 08-3과 같습니다 (과제의 속도 추종 기준 + 20초 동안 넘어지지 않음).
"""

import argparse
import json
from collections import deque

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="보행 정책을 바뀐 물리·센서 조건에서 평가")
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True, help="RSL-RL 체크포인트 경로")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=7, help="평가용 난수 시드")
parser.add_argument("--friction", type=float, default=1.0, help="발과 지면 사이 정지 마찰 계수 (PhysX 동마찰은 0.75배)")
parser.add_argument("--mass_scale", type=float, default=1.0, help="몸통 질량 배율")
parser.add_argument("--noise_scale", type=float, default=0.0, help="관측 잡음 배율 (1.0 = 학습 설정의 잡음)")
parser.add_argument("--delay_steps", type=int, default=0, help="행동 지연 (제어 스텝, 1스텝 = 20ms)")
parser.add_argument("--push", type=float, default=0.0, help="5초마다 몸통 수평 속도를 바꾸는 크기 (m/s)")
parser.add_argument("--dump_obs", default=None, help="정책 입력(.npy)과 관절 정보(.json)를 저장할 경로 (09-3, 09-5용)")
parser.add_argument("--record_dir", default=None, help="지정하면 평가 대신 같은 조건을 영상으로 녹화할 폴더 (--viz kit 필요)")
parser.add_argument("--record_steps", type=int, default=500, help="녹화할 제어 스텝 수 (1스텝 = 20ms)")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()
if args_cli.record_dir:
    args_cli.enable_cameras = True  # Kit 화면을 영상으로 저장하려면 렌더링 확장이 필요합니다

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def apply_conditions(cfg):
    """무작위화를 끄고 모든 환경을 명령줄에서 고른 한 조건으로 맞춥니다."""
    events = cfg.events
    push = events.push_robot  # play_mode()가 지우므로 미리 보관
    cfg.play_mode()
    cfg.scene.num_envs = args_cli.num_envs  # play_mode()가 환경 수를 줄이므로 다시 지정
    cfg.seed = args_cli.seed
    f = args_cli.friction
    if type(cfg.sim.physics).__name__.startswith("Newton"):
        # Newton(MuJoCo Warp)은 두 물체의 마찰 중 큰 값을 쓴다. 지면(1.0)을 낮춰야 로봇 쪽 값이 적용된다
        cfg.scene.terrain.physics_material.static_friction = 0.01
        cfg.scene.terrain.physics_material.dynamic_friction = 0.01
    events.physics_material.params["static_friction_range"] = (f, f)
    events.physics_material.params["dynamic_friction_range"] = (0.75 * f, 0.75 * f)
    if events.add_base_mass is not None:
        events.add_base_mass.params["mass_distribution_params"] = (args_cli.mass_scale, args_cli.mass_scale)
    events.base_com = None
    if args_cli.push > 0:
        p = args_cli.push
        push.interval_range_s = (5.0, 5.0)
        push.params["velocity_range"] = {"x": (-p, p), "y": (-p, p)}
        events.push_robot = push
    if args_cli.noise_scale > 0:
        policy_obs = cfg.observations.policy
        policy_obs.enable_corruption = True
        for term in vars(policy_obs).values():
            noise = getattr(term, "noise", None)
            if noise is not None:
                noise.n_min *= args_cli.noise_scale
                noise.n_max *= args_cli.noise_scale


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


def evaluate(base, step):
    """step()은 한 스텝을 진행하고 (끝남, 시간 초과) 텐서를 돌려주는 함수입니다."""
    n, device = base.num_envs, base.device
    robot = base.scene["robot"]
    active = torch.ones(n, dtype=torch.bool, device=device)
    fell = torch.zeros(n, dtype=torch.bool, device=device)
    lin_err, ang_err, count = (torch.zeros(n, device=device) for _ in range(3))
    with torch.inference_mode():
        for _ in range(int(base.max_episode_length)):
            command = base.command_manager.get_command("base_velocity").clone()
            done, timeout = step()
            alive = active & ~done
            v = robot.data.root_lin_vel_b.torch[:, :2]
            w = robot.data.root_ang_vel_b.torch[:, 2]
            lin_err += torch.linalg.norm(command[:, :2] - v, dim=1) * alive
            ang_err += (command[:, 2] - w).abs() * alive
            count += alive
            fell |= active & done & ~timeout
            active = alive
    lin_mean, ang_mean = lin_err / count.clamp(min=1), ang_err / count.clamp(min=1)
    cmd_cfg = base.command_manager.get_term("base_velocity").cfg
    task_ok = (lin_mean < cmd_cfg.vel_xy_success_threshold) & (ang_mean < cmd_cfg.vel_yaw_success_threshold)
    rate = lambda x: x.float().mean().item()  # noqa: E731
    a = args_cli
    print("[평가] 마찰 | 질량 배율 | 잡음 배율 | 지연 스텝 | 밀기 | 넘어짐 | 선속도 오차 | 각속도 오차 | 성공률")
    print(
        f"[평가] {a.friction} | {a.mass_scale} | {a.noise_scale} | {a.delay_steps} | {a.push} | {rate(fell):.3f}"
        f" | {lin_mean.mean().item():.3f} | {ang_mean.mean().item():.3f} | {rate(task_ok & ~fell):.3f}",
        flush=True,
    )


def base_dt(cfg):
    return cfg.sim.dt * cfg.decimation


def main():
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
    apply_conditions(env_cfg)
    add_recorder(env_cfg)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device or agent_cfg.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(instantiate(env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        robot = env.unwrapped.scene["robot"]
        print(f"[평가] 물리 {type(env_cfg.sim.physics).__name__}, 환경 {env.num_envs}개, 시드 {args_cli.seed}")
        print(f"[평가] 관절 순서: {' '.join(robot.joint_names)}")
        torch.manual_seed(args_cli.seed)
        env.unwrapped.reset()
        obs = env.get_observations()
        # 지연: 정책의 출력을 큐에 넣고 delay_steps만큼 오래된 행동을 실행 (처음에는 0 = 기본 자세)
        queue = deque([torch.zeros(env.num_envs, env.num_actions, device=env.unwrapped.device)] * args_cli.delay_steps)
        saved = []

        def step():
            nonlocal obs
            if args_cli.dump_obs and len(saved) < 200:
                saved.append(obs["policy"][:8].cpu().numpy().copy())
            queue.append(policy(obs).clone())
            obs, _, dones, extras = env.step(queue.popleft())
            return dones.bool(), extras["time_outs"].bool()

        if args_cli.record_dir:
            record(step)
        else:
            evaluate(env.unwrapped, step)
        if args_cli.dump_obs:
            np.save(args_cli.dump_obs, np.stack(saved))  # (스텝, 환경 8개, 관측)
            meta = {
                "joint_names": list(robot.joint_names),
                "default_joint_pos": [round(x, 6) for x in robot.data.default_joint_pos.torch[0].tolist()],
                "action_scale": env_cfg.actions.joint_pos.scale,
                "period_s": base_dt(env_cfg),
            }
            with open(args_cli.dump_obs.replace(".npy", ".json"), "w") as f:
                json.dump(meta, f, indent=2)
            print(f"[평가] 정책 입력 저장: {args_cli.dump_obs}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
