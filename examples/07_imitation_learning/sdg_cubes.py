"""07-4 Replicator로 큐브 탐지용 합성데이터 만들기.

테이블 위에 빨강·초록·파랑 큐브 세 개와 라벨 없는 방해물(회색 구)을 놓고, 프레임마다 큐브 위치와 회전,
카메라 위치, 조명 밝기를 무작위로 바꿔 RGB, 깊이, 시맨틱 분할, 2D 바운딩 박스를 저장합니다.

    uv run --extra isaacsim python <이 파일 경로> --out datasets/sdg_train --frames 1000 --seed 0

화면 없이(headless) 실행합니다. 출력 폴더에는 BasicWriter 형식의 파일이 프레임마다 저장됩니다.
"""

import argparse

parser = argparse.ArgumentParser(description="큐브 탐지용 합성데이터 생성")
parser.add_argument("--out", required=True, help="출력 폴더")
parser.add_argument("--frames", type=int, default=100, help="생성할 프레임 수")
parser.add_argument("--seed", type=int, default=0, help="무작위화 시드")
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
parser.add_argument(
    "--fixed_view", action="store_true", help="카메라와 조명은 고정하고 물체 위치만 무작위로 (비교 실험용)"
)
parser.add_argument("--hard", action="store_true", help="학습 범위 밖의 먼 카메라와 어두운 조명 (평가용)")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402

CUBES = {"red_cube": (0.8, 0.1, 0.1), "green_cube": (0.1, 0.7, 0.1), "blue_cube": (0.1, 0.2, 0.8)}
NUM_DISTRACTORS = 4
# 무작위화 범위: 카메라 거리(m), 높이각(도), 돔 조명과 해의 밝기
DIST, ELEV, DOME, SUN = (0.9, 1.6), (25, 70), (200, 1500), (500, 4000)
if args.hard:
    DIST, ELEV, DOME, SUN = (1.8, 3.0), (15, 30), (30, 150), (50, 400)
rng = np.random.default_rng(args.seed)

rep.orchestrator.set_capture_on_play(False)
rep.functional.create.xform(name="World")
dome = rep.functional.create.dome_light(intensity=800, parent="/World", name="Dome")
sun = rep.functional.create.distant_light(intensity=2000, parent="/World", name="Sun")

table = rep.functional.create.plane(parent="/World", name="Table", scale=(4, 4, 1))
rep.functional.create.material(mdl="OmniPBR.mdl", bind_prims=[table], diffuse_color_constant=(0.55, 0.45, 0.35))

cubes = []
for name, color in CUBES.items():
    cube = rep.functional.create.cube(parent="/World", name=name, scale=0.1)
    rep.functional.create.material(mdl="OmniPBR.mdl", bind_prims=[cube], diffuse_color_constant=color)
    rep.functional.modify.semantics(cube, {"class": name}, mode="add")  # 이 라벨이 분할과 박스에 쓰임
    cubes.append(cube)

distractors = []
for i in range(NUM_DISTRACTORS):
    sphere = rep.functional.create.sphere(parent="/World", name=f"distractor_{i}", scale=0.08)
    rep.functional.create.material(mdl="OmniPBR.mdl", bind_prims=[sphere], diffuse_color_constant=(0.5, 0.5, 0.5))
    distractors.append(sphere)

# 기본 clipping_range는 (1.0, 1000000.0)이라 카메라에서 1m 안쪽이 잘립니다. 이 장면은 1m 안팎에서 찍으므로 줄입니다.
cam = rep.functional.create.camera(
    position=(1.2, 0, 1.0), look_at=(0, 0, 0), clipping_range=(0.01, 100.0), parent="/World", name="Camera"
)
rp = rep.create.render_product(cam, (args.width, args.height), name="sdg")

os.makedirs(args.out, exist_ok=True)
backend = rep.backends.get("DiskBackend")
backend.initialize(output_dir=os.path.abspath(args.out))
writer = rep.writers.get("BasicWriter")
writer.initialize(
    backend=backend,
    rgb=True,
    distance_to_image_plane=True,
    semantic_segmentation=True,
    colorize_semantic_segmentation=True,
    bounding_box_2d_tight=True,
)
writer.attach(rp)


def sample_positions(n, half=0.35, min_gap=0.15):
    """테이블 위 사각형 안에서 서로 min_gap 이상 떨어진 위치 n개를 뽑습니다."""
    points = []
    while len(points) < n:
        p = rng.uniform(-half, half, size=2)
        if all(np.linalg.norm(p - q) >= min_gap for q in points):
            points.append(p)
    return np.array(points)


start = time.time()
for frame in range(args.frames):
    xy = sample_positions(len(cubes) + len(distractors))
    for i, cube in enumerate(cubes):
        rep.functional.modify.pose(
            cube, position_value=(xy[i, 0], xy[i, 1], 0.05), rotation_value=(0, 0, rng.uniform(0, 360))
        )
    for j, sphere in enumerate(distractors):
        k = len(cubes) + j
        rep.functional.modify.pose(sphere, position_value=(xy[k, 0], xy[k, 1], 0.04))
    if not args.fixed_view:
        # 카메라: 테이블 중심을 바라보며 반구 위의 무작위 위치 (거리 DIST, 높이각 ELEV)
        r, el = rng.uniform(*DIST), np.radians(rng.uniform(*ELEV))
        az = rng.uniform(0, 2 * np.pi)
        cam_pos = (r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el))
        rep.functional.modify.pose(cam, position_value=cam_pos, look_at_value=(0, 0, 0))
        # 조명: 밝기와 해의 방향
        rep.functional.modify.attribute(dome, "inputs:intensity", rng.uniform(*DOME))
        rep.functional.modify.attribute(sun, "inputs:intensity", rng.uniform(*SUN))
        rep.functional.modify.pose(sun, rotation_value=(rng.uniform(-60, 60), rng.uniform(-60, 60), 0))
    app.update()  # 바꾼 값을 장면에 반영한 뒤 촬영
    rep.orchestrator.step(rt_subframes=4)

rep.orchestrator.wait_until_complete()
writer.detach()
print(f"[합성데이터] {args.frames}프레임, {time.time() - start:.1f}초, 출력 {args.out}")
app.close()
