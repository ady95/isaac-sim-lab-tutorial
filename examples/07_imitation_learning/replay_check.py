"""07-1 시연 데이터를 다시 재생해 기록과 얼마나 같은지 확인하기.

시연마다 기록된 초기 상태에서 출발해 기록된 행동을 그대로 넣고(개루프 재생), 매 스텝 시뮬레이션의
로봇 관절과 큐브 위치를 기록된 상태와 비교합니다. 끝에 과제 성공 여부를 판정합니다.

    uv run --extra isaacsim --extra mimic python <이 파일 경로> \
        --task Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0 --dataset_file datasets/dataset.hdf5

끝에 붙인 key=value 인자는 과제 설정으로 전달됩니다.
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="시연 데이터 재생 검사")
parser.add_argument("--task", default="Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0", help="과제 이름")
parser.add_argument("--dataset_file", required=True, help="HDF5 시연 파일")
parser.add_argument("--demos", nargs="*", default=None, help="검사할 시연 이름 (생략하면 전부)")
parser.add_argument("--tol", type=float, default=0.01, help="큐브 위치 오차 허용치 (m)")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import torch  # noqa: E402

import isaaclab_mimic.envs  # noqa: E402, F401
import isaaclab_tasks  # noqa: E402, F401
from isaaclab.utils.datasets import HDF5DatasetFileHandler  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, overrides=hydra_overrides)
    success_term = env_cfg.terminations.success
    env_cfg.terminations = None  # 재생 중에 에피소드가 끝나지 않게
    env_cfg.recorders = None

    handler = HDF5DatasetFileHandler()
    handler.open(args_cli.dataset_file)
    names = args_cli.demos or sorted(handler.get_episode_names(), key=lambda k: int(k.split("_")[-1]))

    with launch_simulation(env_cfg, args_cli):
        env = instantiate(env_cfg)
        print("[재생] 시연 | 스텝 | 성공 | 큐브 오차가 처음 허용치를 넘은 스텝 | 최대 큐브 오차(m) | 최대 관절 오차(rad)")
        n_ok = 0
        for name in names:
            ep = handler.load_episode(name, env.device)
            states = ep.data["states"]
            actions = ep.data["actions"]
            env.sim.reset()
            env.reset_to(ep.data["initial_state"], None, is_relative=True)
            first_bad, max_cube, max_joint = None, 0.0, 0.0
            for t, action in enumerate(actions):
                env.step(action.reshape(1, -1))
                now = env.scene.get_state(is_relative=True)
                q_err = (now["articulation"]["robot"]["joint_position"][0]
                         - states["articulation"]["robot"]["joint_position"][t]).abs().max().item()
                c_err = max(
                    (now["rigid_object"][c]["root_pose"][0, :3] - states["rigid_object"][c]["root_pose"][t, :3]).norm().item()
                    for c in states["rigid_object"]
                )
                max_joint, max_cube = max(max_joint, q_err), max(max_cube, c_err)
                if first_bad is None and c_err > args_cli.tol:
                    first_bad = t
            ok = bool(success_term.func(env, **success_term.params)[0])
            n_ok += ok
            print(f"[재생] {name} | {len(actions)} | {ok} | {first_bad} | {max_cube:.3f} | {max_joint:.3f}")
        print(f"[재생] 성공 {n_ok}/{len(names)}")
        env.close()


if __name__ == "__main__":
    main()
