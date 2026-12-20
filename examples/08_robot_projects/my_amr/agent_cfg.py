"""08-2 장애물 회피 과제의 PPO 설정 (RSL-RL)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class AmrPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32  # 반복 한 번에 환경마다 모으는 스텝 수 (3.2초 분량)
    max_iterations = 500  # 학습 반복 횟수
    save_interval = 50  # 체크포인트 저장 간격
    experiment_name = "tutorial_amr"  # logs/rsl_rl/ 아래 결과 폴더 이름
    clip_actions = 1.0
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
