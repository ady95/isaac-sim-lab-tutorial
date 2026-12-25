"""04-2: Franka 팔의 순기구학, 자코비안, 역기구학. numpy만 쓰므로 시뮬레이터 없이도 실행됩니다.

기준점은 두 손가락 끝의 가운데(tip)이고, 좌표는 로봇 받침 기준입니다.

실행 예:
    python franka_kinematics.py
"""

import numpy as np

# 관절마다 (a, d, alpha). Franka 문서의 DH 표(Craig 방식)
DH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
]
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
MAX_VELOCITY = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
READY = np.array([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741])

# 마지막 관절에서 손가락 끝까지: 플랜지 0.107 m + 손가락 끝 0.1034 m, 손은 -45도 돌아가 있다
_c, _s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
TIP = np.array([[_c, -_s, 0, 0], [_s, _c, 0, 0], [0, 0, 1, 0.107 + 0.1034], [0, 0, 0, 1.0]])


def joint_frames(q: np.ndarray) -> list[np.ndarray]:
    """관절 일곱 개의 좌표계와 손가락 끝 좌표계(4x4 행렬)를 차례로 구한다."""
    frames, t = [], np.eye(4)
    for (a, d, alpha), theta in zip(DH, q):
        ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        t = t @ np.array([
            [ct, -st, 0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0, 0, 0, 1.0],
        ])
        frames.append(t)
    return [*frames, t @ TIP]


def forward(q: np.ndarray) -> np.ndarray:
    """관절 각도에서 손가락 끝의 위치와 방향(4x4 행렬)을 구한다."""
    return joint_frames(q)[-1]


def jacobian(q: np.ndarray) -> np.ndarray:
    """관절 속도를 손끝 속도로 바꾸는 6x7 행렬. 위 세 줄은 위치, 아래 세 줄은 회전."""
    *joints, tip = joint_frames(q)
    columns = [np.concatenate([np.cross(t[:3, 2], tip[:3, 3] - t[:3, 3]), t[:3, 2]]) for t in joints]
    return np.array(columns).T


def pose_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """위치 오차 3개(m)와 회전 오차 3개(rad)."""
    r = target[:3, :3] @ current[:3, :3].T
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    norm = np.linalg.norm(axis)
    return np.concatenate([target[:3, 3] - current[:3, 3], axis / norm * angle if norm > 1e-9 else np.zeros(3)])


def inverse(target: np.ndarray, q0: np.ndarray, damping: float = 0.05, iterations: int = 200, posture: float = 0.02):
    """감쇠 최소제곱법으로 역기구학을 푼다. (관절 각도, 성공 여부, 반복 횟수)를 돌려준다.

    답이 여럿이므로, 손끝을 움직이지 않는 범위에서 posture의 세기로 준비 자세 쪽으로 끌어당긴다.
    """
    q = np.array(q0, dtype=float)
    for i in range(iterations):
        error = pose_error(forward(q), target)
        if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
            return q, True, i
        j = jacobian(q)
        dq = j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(6), error)
        dq += posture * (np.eye(7) - np.linalg.pinv(j) @ j) @ (READY - q)
        q = np.clip(q + np.clip(dq, -0.2, 0.2), LOWER, UPPER)
    return q, False, iterations


def look_down(position, yaw: float = 0.0) -> np.ndarray:
    """손가락이 아래를 향하는 자세. yaw는 위에서 본 손의 회전(rad)."""
    c, s = np.cos(yaw), np.sin(yaw)
    target = np.eye(4)
    target[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])
    target[:3, 3] = position
    return target


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    print("준비 자세의 손끝 위치:", forward(READY)[:3, 3])

    print("\n[1] 탁자 위 한 점으로 가기")
    target = look_down([0.45, 0.25, 0.1])
    q, ok, n = inverse(target, READY)
    print(f"  성공 {ok}, 반복 {n}회, 관절 {q}")
    print("  다시 계산한 손끝 위치:", forward(q)[:3, 3])

    print("\n[2] 무작위 목표 1,000개 (탁자 위 x 0.3~0.65, y -0.4~0.4, z 0.02~0.4, 손은 아래로)")
    rng = np.random.default_rng(0)
    goals = [look_down(rng.uniform([0.3, -0.4, 0.02], [0.65, 0.4, 0.4]), rng.uniform(-0.7, 0.7)) for _ in range(1000)]
    for damping in (0.0, 0.01, 0.05, 0.2):
        results = [inverse(g, READY, damping) for g in goals]
        solved = [n for _, ok, n in results if ok]
        print(f"  감쇠 {damping:4.2f}: 성공 {len(solved) / 10:5.1f}%, 평균 반복 {np.mean(solved):5.1f}회")

    print("\n[3] 팔이 닿지 않는 목표")
    q, ok, n = inverse(look_down([0.95, 0.0, 0.1]), READY)
    print(f"  성공 {ok}, 남은 거리 {np.linalg.norm(forward(q)[:3, 3] - [0.95, 0.0, 0.1]):.3f} m")

    print("\n[4] 특이점: 손을 아래로 둔 채 앞으로 뻗어 갈 때, 1 mm 더 나아가는 데 필요한 관절 이동량")
    q = READY
    for x in (0.5, 0.6, 0.7, 0.75, 0.78, 0.79, 0.795, 0.8):
        q, ok, _ = inverse(look_down([x, 0.0, 0.1]), q, 0.01, 2000)
        j, move = jacobian(q), np.array([0.001, 0, 0, 0, 0, 0])
        plain = np.linalg.pinv(j) @ move
        damped = j.T @ np.linalg.solve(j @ j.T + 0.05**2 * np.eye(6), move)
        print(f"  x {x:.3f} m ({'도달' if ok else '실패'}): 팔꿈치 {np.degrees(q[3]):6.1f}도, "
              f"최소 특이값 {np.linalg.svd(j, compute_uv=False)[-1]:.4f}, "
              f"감쇠 없음 {np.degrees(abs(plain).max()):6.3f}도, 감쇠 0.05 {np.degrees(abs(damped).max()):6.3f}도")
