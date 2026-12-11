"""Look-alike Identity Batching (LIB).

With uniform shuffling an identity meets one of its nearest gallery identities
in only ~0.06 of its batches, so SDM almost never sees the confusers it fails
on at test time. LIB builds a share rho of the batches as P identities that are
neighbours in the model's own embedding space (K image-caption pairs each), and
the rest exactly as uniform shuffling does.

The neighbour graph needs no extra encoding pass: the trainer feeds every
batch's detached readouts into an identity bank, and the graph is rebuilt from
per-identity centroids at the start of each epoch. Epoch 1 has no graph and is
therefore all-uniform. ``mode="random"`` keeps the identical P x K layout but
picks the P identities at random, which isolates the effect of neighbourhood
from that of grouping several pairs per identity.
"""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler


class LookAlikeBatchSampler(Sampler[List[int]]):
    """Yields index batches; a ``hard_ratio`` share is P look-alike identities x K pairs.

    Args:
        pair_pids: Identity of every training pair (dataset order).
        pair_image_ids: Image index of every training pair.
        batch_size: Pairs per batch (P * K must equal it).
        ids_per_batch: P, identities in a grouped batch.
        hard_ratio: rho, share of batches built as identity groups (0 = uniform only).
        mode: ``"knn"`` groups a seed with its neighbours, ``"random"`` with random ids.
        pool: Neighbours of a seed are drawn from its ``pool * (P - 1)`` nearest ids.
        seed: Base RNG seed; the epoch is mixed in.
    """

    def __init__(
        self,
        pair_pids: List[int],
        pair_image_ids: List[int],
        batch_size: int,
        ids_per_batch: int,
        hard_ratio: float,
        mode: str = "knn",
        pool: int = 2,
        seed: int = 1,
    ) -> None:
        if batch_size % ids_per_batch:
            raise ValueError("batch_size must be a multiple of ids_per_batch")
        if mode not in ("knn", "random"):
            raise ValueError(f"unknown mode {mode}")
        if not 0.0 <= hard_ratio <= 1.0:
            raise ValueError("hard_ratio must be in [0, 1]")
        self.batch_size = batch_size
        self.P = ids_per_batch
        self.K = batch_size // ids_per_batch
        self.hard_ratio = hard_ratio
        self.mode = mode
        self.pool = pool
        self.seed = seed
        self.epoch = 1

        pids = np.asarray(pair_pids, dtype=np.int64)
        self.uniq, self.pair_id = np.unique(pids, return_inverse=True)  # dense id per pair
        self.n_ids = len(self.uniq)
        self.n_pairs = len(pids)
        self.pairs_of: List[np.ndarray] = [np.empty(0, np.int64)] * self.n_ids
        order = np.argsort(self.pair_id, kind="stable")
        bounds = np.searchsorted(self.pair_id[order], np.arange(self.n_ids + 1))
        for i in range(self.n_ids):
            self.pairs_of[i] = order[bounds[i] : bounds[i + 1]]
        image_ids = np.asarray(pair_image_ids, dtype=np.int64)
        self.n_images = int(image_ids.max()) + 1
        self.image_id_of = np.zeros(self.n_images, dtype=np.int64)
        self.image_id_of[image_ids] = self.pair_id

        self.bank: Optional[torch.Tensor] = None  # [n_images, D] on the feature device
        self.seen: Optional[torch.Tensor] = None
        self.knn: Optional[np.ndarray] = None  # [n_ids, pool * (P - 1)]
        self.stats: Dict[str, float] = {}

    # ---------------------------------------------------------- identity bank
    @torch.no_grad()
    def observe(self, image_ids: torch.Tensor, features: torch.Tensor) -> None:
        """Store the latest (normalised) readout of each image in the batch."""
        features = F.normalize(features.detach().float(), dim=-1).half()
        if self.bank is None:
            self.bank = features.new_zeros(self.n_images, features.size(1))
            self.seen = torch.zeros(self.n_images, dtype=torch.bool, device=features.device)
        index = image_ids.to(features.device)
        self.bank[index] = features
        self.seen[index] = True

    @torch.no_grad()
    def rebuild(self) -> None:
        """Rebuild the identity neighbour graph from the bank's centroids."""
        if self.mode != "knn" or self.bank is None:
            return
        device = self.bank.device
        dense = torch.from_numpy(self.image_id_of).to(device)
        bank = self.bank.float() * self.seen[:, None]
        cent = torch.zeros(self.n_ids, bank.size(1), device=device).index_add_(0, dense, bank)
        has = torch.zeros(self.n_ids, device=device).index_add_(0, dense, self.seen.float()) > 0
        cent = F.normalize(cent, dim=-1)
        width = min(self.pool * (self.P - 1), self.n_ids - 1)
        knn = torch.empty(self.n_ids, width, dtype=torch.long)
        top_sims = []
        for s in range(0, self.n_ids, 4096):
            sim = cent[s : s + 4096] @ cent.t()
            sim[:, ~has] = -2.0
            sim[
                torch.arange(sim.size(0), device=device),
                torch.arange(s, s + sim.size(0), device=device),
            ] = -3.0
            vals, idx = sim.topk(width, dim=1)
            knn[s : s + sim.size(0)] = idx.cpu()
            top_sims.append(vals[:, 0].cpu())
        self.knn = knn.numpy()
        self.has = has.cpu().numpy()
        counts = np.bincount(self.knn[self.has].ravel(), minlength=self.n_ids)
        self.stats = {
            "ids_with_features": float(self.has.mean()),
            "nn1_cos_median": float(torch.cat(top_sims)[torch.from_numpy(self.has)].median()),
            # hubness: how unevenly identities appear in neighbour lists
            "in_degree_max": float(counts.max()),
            "in_degree_p99": float(np.percentile(counts, 99)),
        }

    # ------------------------------------------------------------- iteration
    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.n_pairs / self.batch_size)

    def _group(self, rng: np.random.Generator, seed_id: int) -> List[int]:
        if self.mode == "knn" and self.knn is not None and self.has[seed_id]:
            cand = self.knn[seed_id]
            others = rng.choice(cand, size=self.P - 1, replace=False)
        else:
            others = rng.choice(self.n_ids - 1, size=self.P - 1, replace=False)
            others = others + (others >= seed_id)  # skip the seed itself
        batch: List[int] = []
        for i in [seed_id, *others.tolist()]:
            own = self.pairs_of[i]
            batch.extend(rng.choice(own, size=self.K, replace=len(own) < self.K).tolist())
        return batch

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed * 100003 + self.epoch)
        n_batches = len(self)
        # epoch 1 is uniform in both modes, so the random-group control only
        # differs from the neighbour arm in which identities share a batch
        grouped = self.epoch > 1 and (self.mode == "random" or self.knn is not None)
        n_hard = int(round(self.hard_ratio * n_batches)) if grouped else 0
        kinds = np.zeros(n_batches, dtype=bool)
        kinds[rng.choice(n_batches, size=n_hard, replace=False)] = True
        uniform = rng.permutation(self.n_pairs)
        seeds = rng.permutation(self.n_ids)
        u = s = 0
        self.last_kinds = kinds
        for hard in kinds:
            if hard:
                yield self._group(rng, int(seeds[s % self.n_ids]))
                s += 1
            else:
                if u + self.batch_size > self.n_pairs:  # wrap around, keep batches full
                    uniform = np.concatenate([uniform[u:], rng.permutation(self.n_pairs)])
                    u = 0
                yield uniform[u : u + self.batch_size].tolist()
                u += self.batch_size
