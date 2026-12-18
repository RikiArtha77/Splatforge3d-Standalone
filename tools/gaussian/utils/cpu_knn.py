"""CPU replacement for simple_knn's distCUDA2."""

import torch

# Distance matrix entries computed per batch, about 80 MB of memory
MAX_DISTANCES_PER_BATCH = 20_000_000


def distCPU2(points):
    """Mean squared distance from every point to its 3 nearest neighbours."""

    count = points.shape[0]
    neighbours = min(3, count - 1)
    result = torch.zeros(count, dtype=points.dtype)

    if neighbours < 1:
        return result

    batch = max(MAX_DISTANCES_PER_BATCH // count, 1)

    for start in range(0, count, batch):
        distances = torch.cdist(points[start:start + batch], points).square()
        # the closest "neighbour" is the point itself, at distance 0
        nearest = distances.topk(neighbours + 1, dim=1, largest=False).values[:, 1:]
        result[start:start + batch] = nearest.mean(dim=1)

    return result
