import os
import numpy as np
import torch
import torch.nn as nn

from typing import Callable, Tuple, Dict, Optional
from offlinerlkit.dynamics import EnsembleDynamics
from offlinerlkit.utils.scaler import StandardScaler
from offlinerlkit.utils.logger import Logger


class MOReLDynamics(EnsembleDynamics):
    """
    Pessimistic MDP (P-MDP) dynamics for MOReL
    <Ref: https://arxiv.org/abs/2005.05951>
    """

    def __init__(
        self,
        model: nn.Module,
        optim: torch.optim.Optimizer,
        scaler: StandardScaler,
        terminal_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        halt_penalty: float = 50.0,
        threshold_coef: Optional[float] = 0.995,
        threshold_mode: str = "quantile",
        halt_reward: Optional[float] = None
    ) -> None:
        super().__init__(
            model=model,
            optim=optim,
            scaler=scaler,
            terminal_fn=terminal_fn,
            penalty_coef=0.0
        )
        assert threshold_mode in ["std", "max", "quantile", "fixed"], \
            f"Unsupported threshold_mode: {threshold_mode}"
        self._halt_penalty = halt_penalty
        self._threshold_coef = threshold_coef
        self._threshold_mode = threshold_mode
        self._explicit_halt_reward = halt_reward

        self._discrepancy_mean: Optional[float] = None
        self._discrepancy_std: Optional[float] = None
        self._discrepancy_max: Optional[float] = None
        self._min_reward: Optional[float] = None
        self._usad_threshold: Optional[float] = (
            float(threshold_coef)
            if (threshold_mode == "fixed" and threshold_coef is not None)
            else None
        )
        self._halt_reward: Optional[float] = (
            float(halt_reward) if halt_reward is not None else None
        )

    @property
    def usad_threshold(self) -> Optional[float]:
        return self._usad_threshold

    @property
    def halt_reward(self) -> Optional[float]:
        return self._halt_reward

    def compute_discrepancy(self, mean: torch.Tensor) -> torch.Tensor:
        """
        Compute MOReL ensemble discrepancy over elite models:
            disc(s, a) = max_{i, j in elites} || f_i(s, a) - f_j(s, a) ||_2
        where f_i(s, a) denotes the predicted state delta (equivalently next state) mean.
        """
        elite_idxs = self.model.elites.data.to(device=mean.device, dtype=torch.long)
        elite_means = mean[elite_idxs]
        if getattr(self.model, "_with_reward", True):
            elite_means = elite_means[..., :-1]

        num_elites, batch_size, _ = elite_means.shape
        max_disc = torch.zeros(
            batch_size, device=elite_means.device, dtype=elite_means.dtype
        )
        for i in range(num_elites):
            for j in range(i + 1, num_elites):
                diff = torch.linalg.norm(elite_means[i] - elite_means[j], dim=-1)
                max_disc = torch.maximum(max_disc, diff)
        return max_disc

    @torch.no_grad()
    def calibrate_usad(
        self,
        data: Dict[str, np.ndarray],
        logger: Optional[Logger] = None,
        batch_size: int = 4096
    ) -> Dict[str, float]:
        """
        Calibrate the Unknown State-Action Detector (USAD) threshold and HALT
        absorbing-state reward on the offline dataset D.
        """
        self.model.eval()
        obss = data["observations"]
        actions = data["actions"]
        rewards = data["rewards"]
        obs_acts = np.concatenate([obss, actions], axis=-1)
        obs_acts = self.scaler.transform(obs_acts)

        data_size = obs_acts.shape[0]
        discrepancies = []
        for start in range(0, data_size, batch_size):
            batch_inputs = obs_acts[start:start + batch_size]
            mean, _ = self.model(batch_inputs)
            disc = self.compute_discrepancy(mean)
            discrepancies.append(disc.cpu().numpy())

        discrepancies = np.concatenate(discrepancies, axis=0)
        self._discrepancy_mean = float(np.mean(discrepancies))
        self._discrepancy_std = float(np.std(discrepancies))
        self._discrepancy_max = float(np.max(discrepancies))
        self._min_reward = float(np.min(rewards))

        if self._threshold_coef is None:
            self._usad_threshold = None
        elif self._threshold_mode == "std":
            self._usad_threshold = self._discrepancy_mean + self._threshold_coef * self._discrepancy_std
        elif self._threshold_mode == "max":
            self._usad_threshold = self._threshold_coef * self._discrepancy_max
        elif self._threshold_mode == "quantile":
            assert 0.0 <= self._threshold_coef <= 1.0, \
                f"Quantile threshold_coef must be in [0, 1], got {self._threshold_coef}"
            self._usad_threshold = float(np.quantile(discrepancies, self._threshold_coef))
        elif self._threshold_mode == "fixed":
            self._usad_threshold = float(self._threshold_coef)

        if self._explicit_halt_reward is not None:
            self._halt_reward = float(self._explicit_halt_reward)
        else:
            self._halt_reward = float(self._min_reward - self._halt_penalty)

        stats = {
            "discrepancy_mean": self._discrepancy_mean,
            "discrepancy_std": self._discrepancy_std,
            "discrepancy_max": self._discrepancy_max,
            "discrepancy_p95": float(np.quantile(discrepancies, 0.95)),
            "discrepancy_p99": float(np.quantile(discrepancies, 0.99)),
            "min_reward": self._min_reward,
            "usad_threshold": self._usad_threshold if self._usad_threshold is not None else float("inf"),
            "halt_reward": self._halt_reward
        }

        if logger is not None:
            thresh_str = f"{self._usad_threshold:.4f}" if self._usad_threshold is not None else "None"
            logger.log(
                "USAD calibrated - disc mean: {:.4f}, std: {:.4f}, p95: {:.4f}, p99: {:.4f}, "
                "max: {:.4f}, threshold ({}: {}): {}, halt_reward: {:.4f}".format(
                    stats["discrepancy_mean"],
                    stats["discrepancy_std"],
                    stats["discrepancy_p95"],
                    stats["discrepancy_p99"],
                    stats["discrepancy_max"],
                    self._threshold_mode,
                    self._threshold_coef,
                    thresh_str,
                    stats["halt_reward"]
                )
            )

        return stats

    @torch.no_grad()
    def step(
        self,
        obs: np.ndarray,
        action: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        "imagine single forward step in MOReL P-MDP"
        if self._threshold_coef is not None and self._usad_threshold is None:
            raise RuntimeError(
                "USAD threshold is not calibrated. Call `calibrate_usad(data)` "
                "or `train(data, logger)` before calling `step()`."
            )

        obs = np.asarray(obs, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)
        obs_act = np.concatenate([obs, action], axis=-1)
        obs_act = self.scaler.transform(obs_act)
        mean_t, logvar_t = self.model(obs_act)

        discrepancy = self.compute_discrepancy(mean_t).cpu().numpy()

        mean = mean_t.cpu().numpy()
        logvar = logvar_t.cpu().numpy()
        mean[..., :-1] += obs
        std = np.sqrt(np.exp(logvar))

        ensemble_samples = (mean + np.random.normal(size=mean.shape) * std).astype(np.float32)

        # choose one model from ensemble elites
        _, batch_size, _ = ensemble_samples.shape
        model_idxs = self.model.random_elite_idxs(batch_size)
        samples = ensemble_samples[model_idxs, np.arange(batch_size)]

        next_obs = samples[..., :-1]
        reward = samples[..., -1:]
        terminal = self.terminal_fn(obs, action, next_obs).astype(bool)

        info = {
            "raw_reward": reward.copy(),
            "discrepancy": discrepancy[:, None].astype(np.float32)
        }

        # USAD check & absorbing HALT state transition
        if self._usad_threshold is not None:
            unknown = np.logical_or(
                discrepancy > self._usad_threshold,
                ~np.isfinite(discrepancy)
            )[:, None]
            halt_reward = (
                self._halt_reward
                if self._halt_reward is not None
                else -self._halt_penalty
            )
            reward = np.where(unknown, np.float32(halt_reward), reward).astype(np.float32)
            # Keep next_obs finite for HALT transitions (terminal=True prevents bootstrapping)
            next_obs = np.where(unknown, obs, next_obs).astype(np.float32)
            terminal = np.logical_or(terminal, unknown)
        else:
            unknown = np.zeros((batch_size, 1), dtype=bool)

        info["unknown"] = unknown
        return next_obs, reward, terminal, info

    def train(
        self,
        data: Dict,
        logger: Logger,
        max_epochs: Optional[float] = None,
        max_epochs_since_update: int = 5,
        batch_size: int = 256,
        holdout_ratio: float = 0.2,
        logvar_loss_coef: float = 0.01
    ) -> None:
        super().train(
            data=data,
            logger=logger,
            max_epochs=max_epochs,
            max_epochs_since_update=max_epochs_since_update,
            batch_size=batch_size,
            holdout_ratio=holdout_ratio,
            logvar_loss_coef=logvar_loss_coef
        )
        self.calibrate_usad(data, logger=logger)
        self.save(logger.model_dir)

    def save(self, save_path: str) -> None:
        super().save(save_path)
        if self._discrepancy_mean is not None:
            np.savez(
                os.path.join(save_path, "usad_stats.npz"),
                discrepancy_mean=self._discrepancy_mean,
                discrepancy_std=self._discrepancy_std,
                discrepancy_max=self._discrepancy_max,
                min_reward=self._min_reward,
                usad_threshold=self._usad_threshold if self._usad_threshold is not None else np.nan,
                halt_reward=self._halt_reward if self._halt_reward is not None else np.nan,
                threshold_mode=self._threshold_mode,
                threshold_coef=self._threshold_coef if self._threshold_coef is not None else np.nan
            )

    def load(self, load_path: str) -> None:
        super().load(load_path)
        self.model.eval()
        stats_path = os.path.join(load_path, "usad_stats.npz")
        if os.path.exists(stats_path):
            stats = np.load(stats_path, allow_pickle=False)
            self._discrepancy_mean = float(stats["discrepancy_mean"])
            self._discrepancy_std = float(stats["discrepancy_std"])
            self._discrepancy_max = float(stats["discrepancy_max"])
            self._min_reward = float(stats["min_reward"])

            if self._threshold_coef is None:
                self._usad_threshold = None
            elif self._threshold_mode == "std":
                self._usad_threshold = self._discrepancy_mean + self._threshold_coef * self._discrepancy_std
            elif self._threshold_mode == "max":
                self._usad_threshold = self._threshold_coef * self._discrepancy_max
            elif self._threshold_mode == "fixed":
                self._usad_threshold = float(self._threshold_coef)
            elif self._threshold_mode == "quantile":
                saved_mode = str(stats["threshold_mode"])
                saved_coef = float(stats["threshold_coef"])
                saved_thresh = float(stats["usad_threshold"])
                if saved_mode == "quantile" and np.isclose(saved_coef, self._threshold_coef) and not np.isnan(saved_thresh):
                    self._usad_threshold = saved_thresh
                else:
                    self._usad_threshold = None

            if self._explicit_halt_reward is not None:
                self._halt_reward = float(self._explicit_halt_reward)
            else:
                self._halt_reward = float(self._min_reward - self._halt_penalty)
        else:
            self._discrepancy_mean = None
            self._discrepancy_std = None
            self._discrepancy_max = None
            self._min_reward = None
            self._usad_threshold = (
                float(self._threshold_coef)
                if (self._threshold_mode == "fixed" and self._threshold_coef is not None)
                else None
            )
            self._halt_reward = (
                float(self._explicit_halt_reward)
                if self._explicit_halt_reward is not None
                else None
            )
