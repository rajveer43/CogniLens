"""Activation routing: cluster residual directions so each cluster gets its own expert Jacobian."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Router:
    """Normalise, centre, project on principal components, then take the nearest centroid."""

    mean: torch.Tensor
    components: torch.Tensor  # [hidden, projection]
    centroids: torch.Tensor  # [experts, projection]

    def project(self, points: torch.Tensor) -> torch.Tensor:
        points = points.float().cpu()
        return (points / points.norm(dim=-1, keepdim=True) - self.mean) @ self.components

    def assign(self, points: torch.Tensor) -> torch.Tensor:
        return torch.cdist(self.project(points), self.centroids).argmin(1)


def fit_router(points: torch.Tensor, experts: int, projection: int, iterations: int, seed: int) -> Router:
    points = points.float().cpu()
    if len(points) < experts:
        raise ValueError(f"{experts} experts need at least that many activations; got {len(points)}.")
    unit = points / points.norm(dim=-1, keepdim=True)
    mean = unit.mean(0)
    centred = unit - mean
    vectors = torch.linalg.eigh(centred.T @ centred / max(len(points) - 1, 1)).eigenvectors
    components = vectors[:, -min(projection, points.shape[1]):].flip(1)
    return Router(mean, components, kmeans(centred @ components, experts, iterations, seed))


def kmeans(points: torch.Tensor, k: int, iterations: int, seed: int) -> torch.Tensor:
    """Lloyd's algorithm with k-means++ seeding; an emptied cluster restarts at the farthest point."""
    rng = torch.Generator().manual_seed(seed)
    centroids = [points[int(torch.randint(len(points), (1,), generator=rng))]]
    while len(centroids) < k:
        nearest = torch.cdist(points, torch.stack(centroids)).pow(2).min(1).values
        centroids.append(points[int(torch.multinomial(nearest.clamp(min=1e-12), 1, generator=rng))])
    current = torch.stack(centroids)
    for _ in range(iterations):
        distance = torch.cdist(points, current)
        owner = distance.argmin(1)
        farthest = int(distance.gather(1, owner[:, None]).argmax())
        updated = torch.stack([points[owner == i].mean(0) if (owner == i).any() else points[farthest]
                               for i in range(k)])
        shift = (updated - current).norm(dim=1).max()
        current = updated
        if shift < 1e-6:
            break
    return current
