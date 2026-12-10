import argparse
import random

import gym
import d4rl

import numpy as np
import torch


from offlinerlkit.nets import MLP
from offlinerlkit.modules import ActorProb, Critic, TanhDiagGaussian, EnsembleDynamicsModel
from offlinerlkit.dynamics import MOReLDynamics
from offlinerlkit.utils.scaler import StandardScaler
from offlinerlkit.utils.termination_fns import get_termination_fn
from offlinerlkit.utils.load_dataset import qlearning_dataset
from offlinerlkit.buffer import ReplayBuffer
from offlinerlkit.utils.logger import Logger, make_log_dirs
from offlinerlkit.policy_trainer import MBPolicyTrainer
from offlinerlkit.policy import MOReLPolicy


"""
suggested hypers (verified with 4 seeds x 3000 epochs on D4RL MuJoCo-v2; see README benchmark table)
All 9 tasks share unified long-horizon rollout settings: rollout-length=500, rollout-batch-size=1000
(scale rollout-batch-size inversely with rollout-length to keep fake_buffer size ~250k-500k * model_retain_epochs;
e.g. rollout-length=50 with rollout-batch-size=5000 is also a strong low-variance option).

halfcheetah-medium-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=std, threshold-coef=3.0, halt-penalty=10.0, real-ratio=0.5
hopper-medium-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=quantile, threshold-coef=0.998, halt-penalty=50.0, real-ratio=0.5, auto-alpha=False, alpha=0.2
walker2d-medium-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=quantile, threshold-coef=0.99, halt-penalty=30.0, real-ratio=0.5
halfcheetah-medium-replay-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=max, threshold-coef=0.3, halt-penalty=50.0, real-ratio=0.5
hopper-medium-replay-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=max, threshold-coef=0.25, halt-penalty=50.0, real-ratio=0.5
walker2d-medium-replay-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=std, threshold-coef=4.0, halt-penalty=10.0, real-ratio=0.05
halfcheetah-medium-expert-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=max, threshold-coef=0.3, halt-penalty=50.0, real-ratio=0.5
hopper-medium-expert-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=quantile, threshold-coef=0.995, halt-penalty=50.0, real-ratio=0.5, auto-alpha=False, alpha=0.2
walker2d-medium-expert-v2: rollout-length=500, rollout-batch-size=1000, threshold-mode=max, threshold-coef=0.3, halt-penalty=30.0, real-ratio=0.5

USAD threshold calibration modes (calibrated on offline dataset D):
  quantile (default, outlier-resistant): threshold = quantile(disc, threshold_coef), tune in [0.99, 0.998]
  max (MOReL paper scaling): threshold = threshold_coef * max(disc), tune in [0.25, 0.4]
  std: threshold = mean(disc) + threshold_coef * std(disc), tune in [3.0, 4.0]
"""


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def optional_float(v):
    if v is None or str(v).lower() == "none":
        return None
    return float(v)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo-name", type=str, default="morel")
    parser.add_argument("--task", type=str, default="hopper-medium-v2")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dims", type=int, nargs='*', default=[256, 256])
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--auto-alpha", type=str2bool, default=True)
    parser.add_argument("--target-entropy", type=int, default=None)
    parser.add_argument("--alpha-lr", type=float, default=1e-4)

    parser.add_argument("--dynamics-lr", type=float, default=1e-3)
    parser.add_argument("--max-epochs-since-update", type=int, default=5)
    parser.add_argument("--dynamics-max-epochs", type=int, default=None)
    parser.add_argument("--dynamics-hidden-dims", type=int, nargs='*', default=[200, 200, 200, 200])
    parser.add_argument("--dynamics-weight-decay", type=float, nargs='*', default=[2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4])
    parser.add_argument("--n-ensemble", type=int, default=7)
    parser.add_argument("--n-elites", type=int, default=5)
    parser.add_argument("--rollout-freq", type=int, default=1000)
    parser.add_argument("--rollout-batch-size", type=int, default=1000)
    parser.add_argument("--rollout-length", type=int, default=500)
    parser.add_argument("--halt-penalty", type=float, default=50.0)
    parser.add_argument("--threshold-coef", type=optional_float, default=0.995)
    parser.add_argument("--threshold-mode", type=str, default="quantile", choices=["quantile", "max", "std", "fixed"])
    parser.add_argument("--halt-reward", type=float, default=None)
    parser.add_argument("--model-retain-epochs", type=int, default=5)
    parser.add_argument("--real-ratio", type=float, default=0.5)
    parser.add_argument("--load-dynamics-path", type=str, default=None)

    parser.add_argument("--bc-pretrain", type=str2bool, default=True)
    parser.add_argument("--bc-epoch", type=int, default=5)
    parser.add_argument("--bc-batch-size", type=int, default=256)
    parser.add_argument("--bc-lr", type=float, default=1e-4)

    parser.add_argument("--epoch", type=int, default=3000)
    parser.add_argument("--step-per-epoch", type=int, default=1000)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def train(args=None):
    if args is None:
        args = get_args()

    # create env and dataset
    env = gym.make(args.task)
    """
    Here we use our own implementation of qlearning_dataset for mbrl algos.
    This is because for the d4rl.qlearning_dataset, it will take the obs[i+1] as the next obs,
    which though has no effect for q learning but leads bug for dynamics learning.
    However, I can only ensure our new implementation works well on Mujoco. I don't test it on other tasks like Antmaze.
    Therefore, I suggest you to use the original impl if you run those tasks.
    """
    if 'hopper' in args.task or 'halfcheetah' in args.task or 'walker2d' in args.task:
        dataset = qlearning_dataset(env)
    else:
        dataset = d4rl.qlearning_dataset(env)
    args.obs_shape = env.observation_space.shape
    args.action_dim = np.prod(env.action_space.shape)
    args.max_action = env.action_space.high[0]

    # seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    env.seed(args.seed)

    # create policy model
    actor_backbone = MLP(input_dim=np.prod(args.obs_shape), hidden_dims=args.hidden_dims)
    critic1_backbone = MLP(input_dim=np.prod(args.obs_shape) + args.action_dim, hidden_dims=args.hidden_dims)
    critic2_backbone = MLP(input_dim=np.prod(args.obs_shape) + args.action_dim, hidden_dims=args.hidden_dims)
    dist = TanhDiagGaussian(
        latent_dim=getattr(actor_backbone, "output_dim"),
        output_dim=args.action_dim,
        unbounded=True,
        conditioned_sigma=True,
        max_mu=args.max_action
    )
    actor = ActorProb(actor_backbone, dist, args.device)
    critic1 = Critic(critic1_backbone, args.device)
    critic2 = Critic(critic2_backbone, args.device)
    actor_optim = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic1_optim = torch.optim.Adam(critic1.parameters(), lr=args.critic_lr)
    critic2_optim = torch.optim.Adam(critic2.parameters(), lr=args.critic_lr)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(actor_optim, args.epoch)

    if args.auto_alpha:
        target_entropy = args.target_entropy if args.target_entropy is not None \
            else -np.prod(env.action_space.shape)

        args.target_entropy = target_entropy

        log_alpha = torch.zeros(1, requires_grad=True, device=args.device)
        alpha_optim = torch.optim.Adam([log_alpha], lr=args.alpha_lr)
        alpha = (target_entropy, log_alpha, alpha_optim)
    else:
        alpha = args.alpha

    # create dynamics (MOReL P-MDP)
    load_dynamics_model = True if args.load_dynamics_path else False
    dynamics_model = EnsembleDynamicsModel(
        obs_dim=np.prod(args.obs_shape),
        action_dim=args.action_dim,
        hidden_dims=args.dynamics_hidden_dims,
        num_ensemble=args.n_ensemble,
        num_elites=args.n_elites,
        weight_decays=args.dynamics_weight_decay,
        device=args.device
    )
    dynamics_optim = torch.optim.Adam(
        dynamics_model.parameters(),
        lr=args.dynamics_lr
    )
    scaler = StandardScaler()
    termination_fn = get_termination_fn(task=args.task)
    dynamics = MOReLDynamics(
        dynamics_model,
        dynamics_optim,
        scaler,
        termination_fn,
        halt_penalty=args.halt_penalty,
        threshold_coef=args.threshold_coef,
        threshold_mode=args.threshold_mode,
        halt_reward=args.halt_reward
    )

    if args.load_dynamics_path:
        dynamics.load(args.load_dynamics_path)

    # create policy
    policy = MOReLPolicy(
        dynamics,
        actor,
        critic1,
        critic2,
        actor_optim,
        critic1_optim,
        critic2_optim,
        tau=args.tau,
        gamma=args.gamma,
        alpha=alpha
    )

    # create buffer
    real_buffer = ReplayBuffer(
        buffer_size=len(dataset["observations"]),
        obs_shape=args.obs_shape,
        obs_dtype=np.float32,
        action_dim=args.action_dim,
        action_dtype=np.float32,
        device=args.device
    )
    real_buffer.load_dataset(dataset)
    fake_buffer = ReplayBuffer(
        buffer_size=args.rollout_batch_size * args.rollout_length * args.model_retain_epochs,
        obs_shape=args.obs_shape,
        obs_dtype=np.float32,
        action_dim=args.action_dim,
        action_dtype=np.float32,
        device=args.device
    )

    # log
    log_dirs = make_log_dirs(
        args.task,
        args.algo_name,
        args.seed,
        vars(args),
        record_params=["threshold_mode", "threshold_coef", "halt_penalty", "rollout_length"]
    )
    # key: output file name, value: output handler type
    output_config = {
        "consoleout_backup": "stdout",
        "policy_training_progress": "csv",
        "dynamics_training_progress": "csv",
        "tb": "tensorboard"
    }
    logger = Logger(log_dirs, output_config)
    logger.log_hyperparameters(vars(args))

    # create policy trainer
    policy_trainer = MBPolicyTrainer(
        policy=policy,
        eval_env=env,
        real_buffer=real_buffer,
        fake_buffer=fake_buffer,
        logger=logger,
        rollout_setting=(args.rollout_freq, args.rollout_batch_size, args.rollout_length),
        epoch=args.epoch,
        step_per_epoch=args.step_per_epoch,
        batch_size=args.batch_size,
        real_ratio=args.real_ratio,
        eval_episodes=args.eval_episodes,
        lr_scheduler=lr_scheduler
    )

    # train
    real_data = real_buffer.sample_all()
    if not load_dynamics_model:
        dynamics.train(
            real_data,
            logger,
            max_epochs=args.dynamics_max_epochs,
            max_epochs_since_update=args.max_epochs_since_update
        )
    else:
        dynamics.calibrate_usad(real_data, logger=logger)

    if args.bc_pretrain:
        policy.pretrain(
            real_data,
            n_epoch=args.bc_epoch,
            batch_size=args.bc_batch_size,
            lr=args.bc_lr,
            logger=logger
        )

    policy_trainer.train()


if __name__ == "__main__":
    train()
