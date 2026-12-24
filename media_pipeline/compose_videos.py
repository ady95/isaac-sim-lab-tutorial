"""녹화 영상을 나란히(hstack) 또는 이어 붙이고(concat) 한글 라벨을 넣는다 (FFmpeg).

사용: python3 compose_videos.py <클립 폴더>   → <클립 폴더>/composed/ 에 mp4와 썸네일 PNG
"""
import os
import subprocess
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(SRC, "composed")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
W, BAR, LBL = 1920, 90, 60
os.makedirs(OUT, exist_ok=True)

# (출력 이름, 방식, 제목, [(클립, 라벨)], 자르기 "w:h:x:y" 또는 None)
JOBS = [
    ("06-6_cartpole_before_after", "hstack", "06-6 CartPole: 학습 전과 후",
     [("cartpole_0", "학습 전 (0반복)"), ("cartpole_149", "학습 후 (149반복)")], None),
    ("08-1_lift_franka", "hstack", "08-1 Franka 물체 집어 옮기기 (테이블 위에서 시작, 테이블이 초록색이면 성공)",
     [("lift_own_500", "직접 학습 500반복 · 성공률 0.006"),
      ("lift_own_1499", "직접 학습 1,499반복 · 성공률 0.606"),
      ("lift_pretrained", "공개 정책 15,000반복 · 성공률 0.771")], None),
    ("08-3_go2_rough_training", "hstack", "08-3 Go2 험지 학습: 반복 수에 따른 차이",
     [("go2rough_500", "500반복 정책 · 성공률 0.753"), ("go2rough_1499", "1,499반복 정책 · 성공률 0.981")], None),
    ("08-3_go2_flat_policy_on_rough", "hstack", "08-3 평지에서만 학습한 Go2 정책을 험지에 넣으면",
     [("go2flat_on_flat", "평지에서 평가 · 성공률 0.712"), ("go2flat_on_rough", "험지에서 평가 · 성공률 0.129")], None),
    ("08-4_h1_flat_training", "hstack", "08-4 H1 평지 학습: 100반복과 499반복",
     [("h1flat_100", "100반복 · 성공률 0.555"), ("h1flat_499", "499반복 · 성공률 1.000")], None),
    ("10-2_swingup_reward", "hstack", "10-2 막대 들어 올리기: 보상을 고치기 전과 후 (미는 힘 100N)",
     [("swing_v1", "V1 처음 보상 · 성공률 0.000"), ("swing_v3", "V3 두 번 고친 보상 · 성공률 0.985")], None),
    ("09-2_go2_slippery", "hstack", "09-2 미끄러운 바닥(마찰 0.2)에서 걷는 Go2",
     [("slip_none", "무작위화 없이 학습 · 성공률 0.054"), ("slip_wide", "넓은 무작위화로 학습 · 성공률 0.696")], None),
    ("09-4_joint_order", "hstack", "09-4 Newton에서 학습한 정책을 PhysX에서 재생하면",
     [("order_wrong", "관절 순서를 맞추지 않음 · 성공률 0.000"), ("order_fixed", "관절 순서를 맞춤 · 성공률 0.985")], None),
    ("07-5_state_machine_vs_ppo", "hstack", "07-5 큐브를 집어 목표 위치로 옮기기",
     [("cube_sm", "상태 기계 (규칙) · 성공률 0.592"), ("cube_ppo", "강화학습 PPO 1,499반복 (시드 1) · 성공률 0.000")], None),
]

# 썸네일로 쓸 시각(초). 두 화면의 차이가 보이는 순간을 고른다 (없으면 4초)
THUMB_AT = {"10-2_swingup_reward": 3.6, "09-2_go2_slippery": 1.0, "07-5_state_machine_vs_ppo": 2.8}


def txt(path, s):
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)
    return path


def label(fname, size, h, color="black"):
    return f"drawtext=fontfile={FONT}:textfile={fname}:fontsize={size}:fontcolor={color}:x=(w-text_w)/2:y=({h}-text_h)/2"


def run(cmd):
    return subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *cmd]).returncode


for name, mode, title, clips, crop in JOBS:
    paths = [os.path.join(SRC, c + ".mp4") for c, _ in clips]
    if any(not os.path.exists(p) for p in paths):
        print(f"[건너뜀] {name}")
        continue
    n = len(clips)
    tf = txt(os.path.join(OUT, f".{name}_title.txt"), title)
    ins, parts = [], []
    for p in paths:
        ins += ["-i", p]
    if mode == "hstack":
        w = W // n
        h = w * 3 // 4 if crop else w * 9 // 16
        for i, (_, lab) in enumerate(clips):
            lf = txt(os.path.join(OUT, f".{name}_{i}.txt"), lab)
            pre = f"crop={crop}," if crop else ""
            parts.append(f"[{i}:v]fps=30,{pre}scale={w}:{h},pad={w}:{h + LBL}:0:{LBL}:color=white,"
                         f"{label(lf, 30 if n == 2 else 26, LBL)}[v{i}]")
        stack = "".join(f"[v{i}]" for i in range(n))
        fc = ";".join(parts) + f";{stack}hstack=inputs={n}:shortest=1,pad={W}:ih+{BAR}:0:{BAR}:color=0x1f2937,{label(tf, 40, BAR, 'white')}[out]"
    else:  # concat: 한 클립씩 전체 화면, 아래 라벨 띠
        for i, (_, lab) in enumerate(clips):
            lf = txt(os.path.join(OUT, f".{name}_{i}.txt"), f"{i + 1}/{n}  {lab}")
            parts.append(f"[{i}:v]fps=30,scale={W}:1080,setsar=1,pad={W}:1080+{BAR + LBL}:0:{BAR}:color=0x1f2937,"
                         f"{label(tf, 40, BAR, 'white')},"
                         f"drawbox=x=0:y=ih-{LBL}:w=iw:h={LBL}:color=white:t=fill,"
                         f"drawtext=fontfile={FONT}:textfile={lf}:fontsize=34:fontcolor=black:x=(w-text_w)/2:y=h-{LBL}+({LBL}-text_h)/2[v{i}]")
        stack = "".join(f"[v{i}]" for i in range(n))
        fc = ";".join(parts) + f";{stack}concat=n={n}:v=1:a=0[out]"
    mp4 = os.path.join(OUT, name + ".mp4")
    rc = run([*ins, "-filter_complex", fc, "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
              "-crf", "20", "-movflags", "+faststart", mp4])
    if rc != 0:
        print(f"[실패] {name} rc={rc}")
        continue
    run(["-ss", str(THUMB_AT.get(name, 4)), "-i", mp4, "-frames:v", "1", os.path.join(OUT, name + "_thumb.png")])
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
                         capture_output=True, text=True).stdout.strip()
    print(f"[완료] {name}.mp4 ({float(dur):.1f}초)")
