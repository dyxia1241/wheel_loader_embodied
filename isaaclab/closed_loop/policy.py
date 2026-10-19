"""Small CPU policy used only to smoke-test the train/deploy boundary."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter_ns
from typing import Protocol

import numpy as np


class Policy(Protocol):
    """Minimal inference contract shared by smoke and future learned policies."""

    action_dim: int

    def act(self, observations: np.ndarray) -> np.ndarray: ...


class RbfBcPolicy:
    """Ridge-regression behavior-cloning policy with time RBF features."""

    def __init__(
        self,
        weights: np.ndarray,
        observation_mean: np.ndarray,
        observation_std: np.ndarray,
        rbf_centers: np.ndarray,
        rbf_sigma: float,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float32)
        self.observation_mean = np.asarray(observation_mean, dtype=np.float32)
        self.observation_std = np.asarray(observation_std, dtype=np.float32)
        self.rbf_centers = np.asarray(rbf_centers, dtype=np.float32)
        self.rbf_sigma = float(rbf_sigma)

    @property
    def observation_dim(self) -> int:
        return int(self.observation_mean.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.weights.shape[1])

    def features(self, observations: np.ndarray) -> np.ndarray:
        observations = np.asarray(observations, dtype=np.float32)
        if observations.ndim == 1:
            observations = observations[None, :]
        if observations.shape[-1] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, got {observations.shape[-1]}."
            )
        normalized = (observations - self.observation_mean) / self.observation_std
        progress = observations[:, -1:]
        rbf = np.exp(-0.5 * ((progress - self.rbf_centers[None, :]) / self.rbf_sigma) ** 2)
        return np.concatenate(
            (np.ones((observations.shape[0], 1), dtype=np.float32), normalized, rbf), axis=-1
        )

    def act(self, observations: np.ndarray) -> np.ndarray:
        actions = self.features(observations) @ self.weights
        if not np.isfinite(actions).all():
            raise RuntimeError("Policy produced a non-finite action.")
        return np.clip(actions, -1.0, 1.0).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self.weights,
            observation_mean=self.observation_mean,
            observation_std=self.observation_std,
            rbf_centers=self.rbf_centers,
            rbf_sigma=np.asarray(self.rbf_sigma, dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "RbfBcPolicy":
        with np.load(Path(path), allow_pickle=False) as model:
            return cls(
                weights=model["weights"],
                observation_mean=model["observation_mean"],
                observation_std=model["observation_std"],
                rbf_centers=model["rbf_centers"],
                rbf_sigma=float(model["rbf_sigma"]),
            )


class SafePolicyAdapter:
    """Add bounds, rate limits, timeout fallback, and runtime metrics to a policy."""

    def __init__(
        self,
        policy: Policy,
        safe_action: np.ndarray,
        max_action_delta: float,
        inference_timeout_ms: float,
        failure_action: str = "hold_last",
    ) -> None:
        self.policy = policy
        self.safe_action = np.asarray(safe_action, dtype=np.float32).reshape(1, -1)
        if self.safe_action.shape[1] != self.policy.action_dim:
            raise ValueError("Safe action dimension does not match policy action dimension.")
        if not np.isfinite(self.safe_action).all() or np.max(np.abs(self.safe_action)) > 1.0:
            raise ValueError("Safe action must be finite and inside [-1, 1].")
        if max_action_delta <= 0.0:
            raise ValueError("max_action_delta must be positive.")
        if inference_timeout_ms <= 0.0:
            raise ValueError("inference_timeout_ms must be positive.")
        if failure_action not in {"hold_last", "manifest_safe_action"}:
            raise ValueError("failure_action must be hold_last or manifest_safe_action.")
        self.max_action_delta = float(max_action_delta)
        self.inference_timeout_ms = float(inference_timeout_ms)
        self.failure_action = failure_action
        self._previous_action = self.safe_action.copy()
        self._latencies_ms: list[float] = []
        self._sample_count = 0
        self._fallback_count = 0
        self._exception_count = 0
        self._nonfinite_observation_count = 0
        self._nonfinite_action_count = 0
        self._invalid_shape_count = 0
        self._timeout_count = 0
        self._rate_limited_count = 0
        self._bound_clipped_count = 0

    def reset(self, batch_size: int = 1) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self._previous_action = np.repeat(self.safe_action, batch_size, axis=0)

    def act(self, observations: np.ndarray) -> np.ndarray:
        observations = np.asarray(observations, dtype=np.float32)
        if observations.ndim == 1:
            observations = observations[None, :]
        if observations.ndim != 2:
            raise ValueError("Policy observations must have shape [batch, observation_dim].")
        if self._previous_action.shape[0] != observations.shape[0]:
            self.reset(observations.shape[0])

        start_ns = perf_counter_ns()
        use_fallback = False
        if not np.isfinite(observations).all():
            raw_action = self._previous_action.copy()
            use_fallback = True
            self._nonfinite_observation_count += observations.shape[0]
        else:
            try:
                raw_action = np.asarray(self.policy.act(observations), dtype=np.float32)
                expected_shape = (observations.shape[0], self.policy.action_dim)
                if raw_action.shape != expected_shape:
                    raw_action = self._previous_action.copy()
                    use_fallback = True
                    self._invalid_shape_count += observations.shape[0]
                elif not np.isfinite(raw_action).all():
                    raw_action = self._previous_action.copy()
                    use_fallback = True
                    self._nonfinite_action_count += observations.shape[0]
            except Exception:
                raw_action = self._previous_action.copy()
                use_fallback = True
                self._exception_count += observations.shape[0]
        latency_ms = (perf_counter_ns() - start_ns) / 1.0e6
        self._latencies_ms.append(latency_ms)
        if latency_ms > self.inference_timeout_ms:
            use_fallback = True
            self._timeout_count += observations.shape[0]
        self._sample_count += observations.shape[0]
        if use_fallback:
            if self.failure_action == "manifest_safe_action":
                raw_action = np.repeat(self.safe_action, observations.shape[0], axis=0)
            else:
                raw_action = self._previous_action.copy()
            self._fallback_count += observations.shape[0]

        bounded = np.clip(raw_action, -1.0, 1.0)
        self._bound_clipped_count += int(np.count_nonzero(np.abs(bounded - raw_action) > 1.0e-7))
        delta = bounded - self._previous_action
        limited_delta = np.clip(delta, -self.max_action_delta, self.max_action_delta)
        self._rate_limited_count += int(np.count_nonzero(np.abs(limited_delta - delta) > 1.0e-7))
        action = (self._previous_action + limited_delta).astype(np.float32)
        self._previous_action = action.copy()
        return action

    def diagnostics(self) -> dict[str, float | int | str]:
        latencies = np.asarray(self._latencies_ms, dtype=np.float64)
        if latencies.size == 0:
            latency_mean = latency_p95 = latency_max = 0.0
        else:
            latency_mean = float(latencies.mean())
            latency_p95 = float(np.percentile(latencies, 95))
            latency_max = float(latencies.max())
        return {
            "calls": int(latencies.size),
            "samples": self._sample_count,
            "latency_mean_ms": latency_mean,
            "latency_p95_ms": latency_p95,
            "latency_max_ms": latency_max,
            "fallback_count": self._fallback_count,
            "exception_count": self._exception_count,
            "nonfinite_observation_count": self._nonfinite_observation_count,
            "nonfinite_action_count": self._nonfinite_action_count,
            "invalid_shape_count": self._invalid_shape_count,
            "timeout_count": self._timeout_count,
            "failure_action": self.failure_action,
            "rate_limited_values": self._rate_limited_count,
            "bound_clipped_values": self._bound_clipped_count,
        }
