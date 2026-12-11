"""Token Readout Embedding (TRE).

Every content token is L2-normalised and passed through a residual projection
head

    e_i = W1 x_i + W3 ReLU(BN(W2 x_i)),

and the readout is the per-dimension max over the tokens, L2-normalised by the
consumer. Max-pooling is permutation invariant, so TRE carries no position of
its own: it answers "does this attribute occur anywhere in the input".

A caption can be longer than the budget the text head keeps. The tokens are
then ranked by the attention the terminal readout position pays to them and the
top ones are kept, so the head never has to pool a padded tail.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TokenMLP(nn.Module):
    """Two-layer per-token MLP: fc1 -> BatchNorm -> ReLU -> fc2."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, feature_dim = features.shape
        features = features.reshape(batch_size * token_count, feature_dim)
        features = F.relu(self.bn1(self.fc1(features)))
        features = self.fc2(features)
        return features.view(batch_size, token_count, -1)


class TokenReadout(nn.Module):
    """Project content tokens and max-pool them into one readout."""

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 1024,
        max_tokens: Optional[int] = None,
    ) -> None:
        super().__init__()
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.residual_projection = nn.Linear(input_dim, embed_dim)
        self.mlp = _TokenMLP(input_dim, embed_dim // 2, embed_dim)

    def forward(
        self,
        token_features: torch.Tensor,
        token_scores: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        if token_features.ndim != 3:
            raise ValueError("token_features must have shape [B, L, D]")
        if token_scores.shape != token_features.shape[:2]:
            raise ValueError("token_scores must have shape [B, L]")
        if token_mask.shape != token_features.shape[:2]:
            raise ValueError("token_mask must have shape [B, L]")

        lengths = token_mask.sum(dim=1)
        if (lengths == 0).any():
            raise ValueError("Every sample must contain a content token")
        if self.max_tokens is None:
            kept = lengths
        else:
            kept = lengths.clamp(max=self.max_tokens)
        max_k = int(kept.max().item())

        masked_scores = token_scores.masked_fill(~token_mask, float("-inf"))
        indices = masked_scores.topk(k=max_k, dim=1).indices
        gather_indices = indices.unsqueeze(-1).expand(-1, -1, token_features.shape[-1])
        selected = token_features.gather(dim=1, index=gather_indices)
        # `topk` sorts descending, so column 0 always holds the top-scored token
        # and the trailing columns of a short row are padding.
        valid = torch.arange(max_k, device=selected.device).unsqueeze(0)
        valid = valid < kept.unsqueeze(1)
        selected = F.normalize(selected.float(), p=2, dim=-1)
        selected = selected.to(self.residual_projection.weight.dtype)

        embedded = self.residual_projection(selected) + self.mlp(selected)
        pooled = embedded.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(dim=1).values
        if not torch.isfinite(pooled).all():
            raise RuntimeError("TRE pooling produced a non-finite embedding")
        return pooled.float()
