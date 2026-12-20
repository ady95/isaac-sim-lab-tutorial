"""06-4 직접 만든 CartPole 과제 설정 (Manager-based).

기본 CartPole(Isaac-Cartpole)과 다른 점은 두 가지입니다.
- 막대가 90도 넘게 기울면 에피소드를 끝냅니다 (기본 과제에는 이 종료 조건이 없습니다).
- 성공을 "시간 초과까지 버티고, 끝날 때 막대가 ±0.2rad 안에 서 있음"으로 기록합니다.
"""

import math

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.cartpole import CARTPOLE_CFG
from isaaclab_tasks.core.cartpole.cartpole_common import CartpolePhysicsCfg

from . import mdp

CART = SceneEntityCfg("robot", joint_names=["slider_to_cart"])
POLE = SceneEntityCfg("robot", joint_names=["cart_to_pole"])


@configclass
class SceneCfg(InteractiveSceneCfg):
    """바닥, 카트폴 로봇, 조명."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)))
    robot: ArticulationCfg = replace(CARTPOLE_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DistantLightCfg(intensity=2000.0))


@configclass
class ActionsCfg:
    """행동: 카트를 미는 힘 하나 (정책 출력 1.0 = 100N)."""

    push = base_mdp.JointEffortActionCfg(asset_name="robot", joint_names=["slider_to_cart"], scale=100.0)


@configclass
class ObservationsCfg:
    """관측: 카트 위치, 막대 각도, 두 관절의 속도 (4개 값)."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    """리셋할 때 카트와 막대를 무작위 위치·속도에서 시작합니다."""

    reset_cart = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": CART, "position_range": (-1.0, 1.0), "velocity_range": (-0.5, 0.5)},
    )
    reset_pole = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": POLE,
            "position_range": (-0.25 * math.pi, 0.25 * math.pi),
            "velocity_range": (-0.25 * math.pi, 0.25 * math.pi),
        },
    )


@configclass
class RewardsCfg:
    """보상: 살아 있으면 +1, 실패하면 -2, 막대가 기울수록 감점, 빠른 움직임에 작은 감점."""

    alive = RewTerm(func=base_mdp.is_alive, weight=1.0)
    terminating = RewTerm(func=base_mdp.is_terminated, weight=-2.0)
    pole_pos = RewTerm(func=base_mdp.joint_pos_target_l2, weight=-1.0, params={"asset_cfg": POLE, "target": 0.0})
    cart_vel = RewTerm(func=base_mdp.joint_vel_l1, weight=-0.01, params={"asset_cfg": CART})
    pole_vel = RewTerm(func=base_mdp.joint_vel_l1, weight=-0.005, params={"asset_cfg": POLE})


@configclass
class TerminationsCfg:
    """종료: 시간 초과, 카트가 레일 밖으로 나감, 막대가 90도 넘게 기욺 (이 항이 성공 지표도 기록)."""

    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    cart_out = DoneTerm(func=base_mdp.joint_pos_out_of_manual_limit, params={"asset_cfg": CART, "bounds": (-3.0, 3.0)})
    pole_fallen = DoneTerm(
        func=mdp.pole_fallen, params={"limit": 0.5 * math.pi, "upright_limit": 0.2, "asset_cfg": POLE}
    )


@configclass
class UprightCartpoleEnvCfg(ManagerBasedRLEnvCfg):
    """과제 전체 설정. 환경 4,096개, 제어 주기 60Hz, 에피소드 5초."""

    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=4.0, clone_in_fabric=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 5.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.sim.physics = CartpolePhysicsCfg()
