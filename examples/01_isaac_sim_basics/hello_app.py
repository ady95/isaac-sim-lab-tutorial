"""02-4 실습 1: Isaac Sim 앱을 켜고 버전을 출력한 뒤 끕니다."""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

# omni, pxr, isaacsim.core 계열은 반드시 SimulationApp을 만든 뒤에 가져옵니다.
from isaacsim.core.version import get_version

print("Isaac Sim", get_version()[0], flush=True)

simulation_app.close()
