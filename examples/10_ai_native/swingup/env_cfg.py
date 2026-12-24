"""10-2 막대 들어 올리기 과제 설정. 보상만 다른 세 버전(V1, V2, V3)이 있습니다.

06-4의 과제에서 바꾼 것: 막대가 아래로 매달린 상태에서 시작, 각도 관측을 sin·cos로, 에피소드 10초,
막대 기울기 종료 조건 제거.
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
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)))
    robot: ArticulationCfg = replace(CARTPOLE_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DistantLightCfg(intensity=2000.0))


@configclass
class ActionsCfg:
    push = base_mdp.JointEffortActionCfg(asset_name="robot", joint_names=["slider_to_cart"], scale=100.0)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        cart_pos = ObsTerm(func=base_mdp.joint_pos_rel, params={"asset_cfg": CART})
        pole_dir = ObsTerm(func=mdp.pole_sin_cos, params={"asset_cfg": POLE})
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, scale=0.2)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_cart = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": CART, "position_range": (-0.5, 0.5), "velocity_range": (0.0, 0.0)},
    )
    reset_pole = EventTerm(  # 아래로 매달린 자세(pi) ± 0.3rad
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": POLE,
            "position_range": (math.pi - 0.3, math.pi + 0.3),
            "velocity_range": (-0.1, 0.1),
        },
    )


@configclass
class RewardsV1Cfg:
    """V1: 06-4의 보상을 그대로 가져온 첫 초안."""

    alive = RewTerm(func=base_mdp.is_alive, weight=1.0)
    terminating = RewTerm(func=base_mdp.is_terminated, weight=-2.0)
    pole_pos = RewTerm(func=base_mdp.joint_pos_target_l2, weight=-1.0, params={"asset_cfg": POLE, "target": 0.0})
    cart_vel = RewTerm(func=base_mdp.joint_vel_l1, weight=-0.01, params={"asset_cfg": CART})
    pole_vel = RewTerm(func=base_mdp.joint_vel_l1, weight=-0.005, params={"asset_cfg": POLE})


@configclass
class RewardsV2Cfg:
    """V2: 각도 감점을 막대 끝의 높이 보상으로 바꿈."""

    terminating = RewTerm(func=base_mdp.is_terminated, weight=-2.0)
    height = RewTerm(func=mdp.pole_height, weight=1.0, params={"asset_cfg": POLE})
    cart_vel = RewTerm(func=base_mdp.joint_vel_l1, weight=-0.01, params={"asset_cfg": CART})
    pole_vel = RewTerm(func=base_mdp.joint_vel_l1, weight=-0.005, params={"asset_cfg": POLE})


@configclass
class RewardsV3Cfg(RewardsV2Cfg):
    """V3: 레일 이탈 벌점만 100배로 키움. 가중치에는 시간 간격(1/60초)이 곱해져 -200도 실제로는 -3.3입니다."""

    terminating = RewTerm(func=base_mdp.is_terminated, weight=-200.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    cart_out = DoneTerm(
        func=mdp.cart_out_with_metric,
        params={"bounds": (-3.0, 3.0), "upright_limit": 0.2, "cart_cfg": CART, "pole_cfg": POLE},
    )


@configclass
class SwingupV1EnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=4.0, clone_in_fabric=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsV1Cfg = RewardsV1Cfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 10.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.sim.physics = CartpolePhysicsCfg()


@configclass
class SwingupV2EnvCfg(SwingupV1EnvCfg):
    rewards: RewardsV2Cfg = RewardsV2Cfg()


@configclass
class SwingupV3EnvCfg(SwingupV1EnvCfg):
    rewards: RewardsV3Cfg = RewardsV3Cfg()
