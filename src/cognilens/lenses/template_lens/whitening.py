"""Streaming mean and covariance, and the inverse maps built from them."""

from __future__ import annotations

import torch


class Moments:
    """Mean and covariance in float64 on the CPU, since inverting a covariance amplifies rounding."""

    def __init__(self, dim: int):
        self.count, self.total, self.outer = 0, torch.zeros(dim).double(), torch.zeros(dim, dim).double()

    def update(self, points: torch.Tensor) -> None:
        points = points.detach().cpu().double()
        self.count += len(points)
        self.total += points.sum(0)
        self.outer += points.T @ points

    @property
    def mean(self) -> torch.Tensor:
        return self.total / self.count

    @property
    def covariance(self) -> torch.Tensor:
        return self.outer / self.count - torch.outer(self.mean, self.mean)

    def regularized(self, ridge: float) -> torch.Tensor:
        """``Sigma + lambda I`` with ``lambda = ridge * mean variance``."""
        if self.count < 2:
            raise ValueError("At least two activations are needed to estimate a covariance.")
        covariance = self.covariance
        scale = covariance.diagonal().mean()
        if scale <= 0:
            raise ValueError("The activations do not vary, so they cannot be whitened.")
        return covariance + ridge * scale * torch.eye(len(covariance)).double()


def inverse_sqrt(matrix: torch.Tensor) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.clamp(min=1e-12).rsqrt()) @ vectors.T
