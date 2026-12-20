"""06-3·06-5·06-6 학습 체크포인트를 같은 조건으로 평가하기 (CartPole 계열 과제).

Isaac Lab 저장소 폴더에서 실행합니다. 체크포인트는 학습 결과 폴더의 model_N.pt를 그대로 씁니다.
여러 개를 넘기면 시뮬레이션을 한 번만 띄우고 차례로 평가합니다.

    uv run python <이 파일 경로> --task Isaac-Cartpole --checkpoint <결과 폴더>/model_0.pt <결과 폴더>/model_149.pt

끝에 붙인 key=value 인자(예: env.actions.joint_effort.scale=20.0)는 과제 설정으로 전달됩니다.
모든 환경에서 첫 번째 에피소드 하나씩을 끝까지 실행하고, 체크포인트마다 다음을 출력합니다.

- 생존율: 종료 조건에 걸리지 않고 시간 초과로 끝난 에피소드의 비율 (학습 로그의 success_rate와 같은 정의)
- 직립 성공률: 살아남았고, 마지막 1초 동안 막대 각도가 계속 ±0.2rad(약 11도) 안에 있던 비율
- 평균 막대 각도: 에피소드 전체에서 |막대 각도|의 평균 (rad)
"""

import argparse
import importlib

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="학습 체크포인트를 같은 조건으로 평가하기")
parser.add_argument("--task", default="Isaac-Cartpole", help="과제 이름")
parser.add_argument("--checkpoint", nargs="+", required=True, help="model_N.pt 경로 (여러 개 가능)")
parser.add_argument("--num_envs", type=int, default=1024, help="평가할 환경 수")
parser.add_argument("--seed", type=int, default=7, help="평가용 난수 시드 (초기 상태를 고정)")
parser.add_argument("--register", default=None, help="과제를 등록하는 모듈 이름 (06-4의 직접 만든 과제용)")
parser.add_argument("--upright", type=float, default=0.2, help="직립으로 볼 막대 각도 한계 (rad)")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import torch  # noqa: E402

if args_cli.register:
    importlib.import_module(args_cli.register)

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def evaluate(env, policy, pole_id, seed):
    """첫 에피소드 하나씩을 끝까지 돌려 생존율, 직립 성공률, 평균 막대 각도를 구합니다."""
    base = env.unwrapped
    robot = base.scene["robot"]
    n = base.num_envs
    steps = int(base.max_episode_length)
    last = int(round(1.0 / base.step_dt))  # 마지막 1초에 해당하는 스텝 수

    torch.manual_seed(seed)
    obs, _ = base.reset()
    obs = env.get_observations()
    active = torch.ones(n, dtype=torch.bool, device=base.device)
    failed = torch.zeros(n, dtype=torch.bool, device=base.device)
    tilted = torch.zeros(n, dtype=torch.bool, device=base.device)  # 마지막 1초에 한 번이라도 기울어짐
    angle_sum = torch.zeros(n, device=base.device)
    length = torch.zeros(n, device=base.device)

    with torch.inference_mode():
        for t in range(steps):
            q = robot.data.joint_pos.torch[:, pole_id]
            angle = torch.atan2(torch.sin(q), torch.cos(q)).abs()  # 한 바퀴 돈 각도를 -pi~pi로 접기
            angle_sum += torch.where(active, angle, torch.zeros_like(angle))
            length += active.float()
            if t >= steps - last:
                tilted |= active & (angle > args_cli.upright)
            obs, _, dones, extras = env.step(policy(obs))
            done = dones.bool() & active
            timeout = extras["time_outs"].bool()
            failed |= done & ~timeout
            active &= ~done

    survived = ~failed
    upright = survived & ~tilted
    return survived.float().mean().item(), upright.float().mean().item(), (angle_sum / length).mean().item()


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides
    )
    env_cfg.seed = args_cli.seed
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device or agent_cfg.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(instantiate(env_cfg), clip_actions=agent_cfg.clip_actions)
        pole_id = env.unwrapped.scene["robot"].joint_names.index("cart_to_pole")
        runner = create_rsl_rl_runner(env, agent_cfg)
        print(f"[평가] 과제 {args_cli.task}, 환경 {env.num_envs}개, 평가 시드 {args_cli.seed}")
        print("[평가] 체크포인트 | 생존율 | 직립 성공률 | 평균 막대 각도(rad)")
        for path in args_cli.checkpoint:
            runner.load(path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            survived, upright, angle = evaluate(env, policy, pole_id, args_cli.seed)
            name = path.rsplit("/", 2)[-2:]
            print(f"[평가] {'/'.join(name)} | {survived:.3f} | {upright:.3f} | {angle:.3f}")
        env.close()


if __name__ == "__main__":
    main()
