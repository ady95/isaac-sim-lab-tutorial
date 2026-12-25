"""04-2: 직접 푼 역기구학으로 손끝을 목표에 보내고, 시뮬레이터의 값과 비교합니다.

실행 예:
    python reach.py
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import numpy as np
from isaacsim.core.simulation_manager import SimulationManager

from cell import ARM, ARMATURE, arm_positions, follow_target, load_cell, reset, start, tip_position
from franka_kinematics import LOWER, READY, UPPER, forward, inverse, jacobian, look_down

DT = 1.0 / 120.0
load_cell(simulation_app, DT)
robot = start(simulation_app)
rng = np.random.default_rng(0)
np.set_printoptions(suppress=True)

print("\n[1] 계산한 값과 시뮬레이터의 값 비교 (무작위 자세 50개)")
names = robot.link_names
hand = names.index("panda_hand")
position_errors, jacobian_errors = [], []
for _ in range(50):
    q = rng.uniform(0.8 * LOWER, 0.8 * UPPER)
    reset(robot, q)
    SimulationManager.step()
    now = arm_positions(robot)
    position_errors.append(np.linalg.norm(tip_position(robot) - forward(now)[:3, 3]))
    matrices = robot.get_jacobian_matrices().numpy()[0]
    simulated = matrices[hand - (len(names) - len(matrices))][:, :7]  # 고정된 받침은 표에서 빠진다
    jacobian_errors.append(abs(simulated[3:] - jacobian(now)[3:]).max())
print(f"  손끝 위치 차이: 최대 {1000 * max(position_errors):.3f} mm")
print(f"  자코비안(회전 부분) 차이: 최대 {max(jacobian_errors):.6f}")


def move(q0: np.ndarray, q1: np.ndarray, seconds: float = 1.2) -> float:
    """q0에서 q1까지 움직이고, 도중에 생긴 가장 큰 관절 오차(도)를 돌려준다."""
    previous, worst = q0, 0.0
    for i in range(round((seconds + 0.5) / DT)):
        s = min(1.0, (i + 1) * DT / seconds)
        q = q0 + s * s * (3 - 2 * s) * (q1 - q0)
        follow_target(robot, q, previous, DT)
        previous = q
        SimulationManager.step()
        worst = max(worst, np.degrees(abs(arm_positions(robot) - q)).max())
    return worst


print("\n[2] 손끝을 목표로 보내기")
reset(robot)
q = READY
for target in ([0.45, 0.25, 0.10], [0.55, 0.15, 0.03], [0.40, 0.05, 0.30], [0.45, -0.35, 0.15], [0.60, 0.00, 0.50]):
    goal, ok, count = inverse(look_down(target), q)
    move(q, goal)
    q = goal
    reached = tip_position(robot)
    print(f"  목표 {target}: 풀이 {'성공' if ok else '실패'}({count}회), 도착 {reached.round(4)}, 차이 {1000 * np.linalg.norm(reached - target):.2f} mm")

print("\n[3] 관절 1과 3의 축이 나란해지는 자세: 상자 위에서 탁자 위 24곳으로 갈 때 가장 큰 관절 오차")
begin, _, _ = inverse(look_down([0.45, -0.35, 0.15]), READY)
goals = []
for _ in range(24):
    place = [rng.uniform(0.35, 0.6), rng.uniform(-0.1, 0.3), 0.15]
    goals.append(inverse(look_down(place, rng.uniform(-0.78, 0.78)), begin)[0])
shoulder = np.degrees([abs(goal[1]) for goal in goals])
for armature in (0.0, ARMATURE):
    robot.set_dof_armatures([armature] * 7, dof_indices=ARM)
    worst = []
    for goal in goals:
        reset(robot, begin)
        SimulationManager.step(steps=10)
        worst.append(move(begin, goal))
    worst = np.array(worst)
    near = shoulder < 6
    print(f"  회전자 관성 {armature:3.1f}: 관절 2가 6도 안쪽인 {near.sum()}곳 최대 {worst[near].max():5.2f}도, "
          f"나머지 {(~near).sum()}곳 최대 {worst[~near].max():5.2f}도, 3도 넘게 밀린 곳 {(worst > 3).sum()}곳")
simulation_app.close()
