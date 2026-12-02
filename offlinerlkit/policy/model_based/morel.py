import numpy as np
import torch
import torch.nn as nn

from typing import Dict, Union, Tuple, Optional
from collections import defaultdict
from offlinerlkit.policy import MOPOPolicy
from offlinerlkit.dynamics import BaseDynamics
from offlinerlkit.utils.logger import Logger


class MOReLPolicy(MOPOPolicy):
    """
    MOReL: Model-Based Offline Reinforcement Learning <Ref: https://arxiv.org/abs/2005.05951>
    """

    def __init__(
        self,
        dynamics: BaseDynamics,
        actor: nn.Module,
        critic1: nn.Module,
        critic2: nn.Module,
        actor_optim: torch.optim.Optimizer,
        critic1_optim: torch.optim.Optimizer,
        critic2_optim: torch.optim.Optimizer,
        tau: float = 0.005,
        gamma: float = 0.99,
        alpha: Union[float, Tuple[float, torch.Tensor, torch.optim.Optimizer]] = 0.2
    ) -> None:
        super().__init__(
            dynamics,
            actor,
            critic1,
            critic2,
            actor_optim,
            critic1_optim,
            critic2_optim,
            tau=tau,
            gamma=gamma,
            alpha=alpha
        )

    def pretrain(
        self,
        data: Dict[str, np.ndarray],
        n_epoch: int,
        batch_size: int,
        lr: float,
        logger: Optional[Logger] = None
    ) -> None:
        """
        Optional behavior cloning initialization (MOReL Algorithm 1, Step 5).
        Fits the policy mean action via MSE without collapsing exploration std.
        """
        bc_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)
        observations = data["observations"]
        actions = data["actions"]
        sample_num = observations.shape[0]
        idxs = np.arange(sample_num)

        if logger is not None:
            logger.log("Pretraining policy with behavior cloning:")
        self.actor.train()
        for i_epoch in range(1, n_epoch + 1):
            np.random.shuffle(idxs)
            losses = []
            for start in range(0, sample_num, batch_size):
                batch_idxs = idxs[start:start + batch_size]
                batch_obs = torch.as_tensor(
                    observations[batch_idxs], dtype=torch.float32, device=self.actor.device
                )
                batch_act = torch.as_tensor(
                    actions[batch_idxs], dtype=torch.float32, device=self.actor.device
                )
                dist = self.actor(batch_obs)
                pred_actions, _ = dist.mode()
                bc_loss = ((pred_actions - batch_act) ** 2).mean()

                bc_optim.zero_grad()
                bc_loss.backward()
                bc_optim.step()
                losses.append(bc_loss.item())

            if logger is not None:
                logger.log(f"BC Epoch #{i_epoch}/{n_epoch}, loss: {np.mean(losses):.6f}")

    def rollout(
        self,
        init_obss: np.ndarray,
        rollout_length: int
    ) -> Tuple[Dict[str, np.ndarray], Dict]:

        num_transitions = 0
        num_halts = 0
        rewards_list = []
        discrepancies_list = []
        rollout_transitions = defaultdict(list)

        # rollout in P-MDP
        observations = init_obss
        for _ in range(rollout_length):
            actions = self.select_action(observations)
            next_observations, rewards, terminals, info = self.dynamics.step(observations, actions)
            rollout_transitions["obss"].append(observations)
            rollout_transitions["next_obss"].append(next_observations)
            rollout_transitions["actions"].append(actions)
            rollout_transitions["rewards"].append(rewards)
            rollout_transitions["terminals"].append(terminals)

            num_transitions += len(observations)
            rewards_list.append(rewards.flatten())
            if "unknown" in info:
                num_halts += int(np.sum(info["unknown"]))
            if "discrepancy" in info:
                discrepancies_list.append(info["discrepancy"].flatten())

            nonterm_mask = (~terminals).flatten()
            if nonterm_mask.sum() == 0:
                break

            observations = next_observations[nonterm_mask]

        for k, v in rollout_transitions.items():
            rollout_transitions[k] = np.concatenate(v, axis=0)

        rewards_arr = np.concatenate(rewards_list, axis=0)
        rollout_info = {
            "num_transitions": num_transitions,
            "reward_mean": float(rewards_arr.mean()),
            "halt_ratio": float(num_halts / max(num_transitions, 1))
        }
        if len(discrepancies_list) > 0:
            discrepancies_arr = np.concatenate(discrepancies_list, axis=0)
            rollout_info["discrepancy_mean"] = float(discrepancies_arr.mean())

        return rollout_transitions, rollout_info
