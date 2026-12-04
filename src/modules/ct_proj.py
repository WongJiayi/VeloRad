import torch
import torch.nn as nn


class PerceiverPooling(nn.Module):
    """Perceiver-style cross-attention: variable M patch tokens → N_q fixed queries.

    Replaces AdaptiveAvgPool1D. Each query learns to attend to different spatial
    regions of the CT volume, preserving fine-grained information lost by averaging.
    """

    def __init__(self, input_dim: int, query_dim: int, n_queries: int, n_heads: int = 8):
        super().__init__()
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.empty(1, n_queries, query_dim))
        self.pos_embed = nn.Embedding(n_queries, query_dim)
        self.q_norm = nn.LayerNorm(query_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=n_heads,
            kdim=input_dim,
            vdim=input_dim,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(query_dim)

        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, M, input_dim)  →  (B, N_q, query_dim)"""
        B = x.shape[0]
        pos = torch.arange(self.n_queries, device=x.device)
        q = self.queries.expand(B, -1, -1) + self.pos_embed(pos)
        q = self.q_norm(q)
        out, _ = self.cross_attn(q, x, x)
        return self.out_norm(out)


class CTConditionProjector(nn.Module):
    """Project CT patch tokens into the denoiser's context space.

    Supports two pooling modes:
      use_perceiver=False (legacy): adaptive average pool → linear → LayerNorm
      use_perceiver=True  (v2):    Perceiver cross-attention pooling
    """

    def __init__(
        self,
        ct_dim: int = 1024,
        out_dim: int = 512,
        max_tokens: int = 64,
        use_perceiver: bool = True,
        perceiver_heads: int = 8,
    ):
        super().__init__()
        self.use_perceiver = use_perceiver
        self.max_tokens = max_tokens

        if use_perceiver:
            self.perceiver = PerceiverPooling(
                input_dim=ct_dim,
                query_dim=out_dim,
                n_queries=max_tokens,
                n_heads=perceiver_heads,
            )
        else:
            # Legacy: linear projection + learned positional embedding + LayerNorm
            self.proj = nn.Linear(ct_dim, out_dim)
            self.pos_embed = nn.Embedding(max_tokens, out_dim)
            self.norm = nn.LayerNorm(out_dim)
            nn.init.normal_(self.proj.weight, std=0.02)
            nn.init.zeros_(self.proj.bias)
            nn.init.normal_(self.pos_embed.weight, std=0.02)

    def forward(self, ct_latent: torch.Tensor) -> torch.Tensor:
        """
        ct_latent: (B, M, ct_dim)  — variable or fixed-length patch tokens
        returns:   (B, max_tokens, out_dim)
        """
        if self.use_perceiver:
            return self.perceiver(ct_latent)
        else:
            # Legacy avg-pool path (kept for backward compat with v1 checkpoints)
            import torch.nn.functional as F
            t = ct_latent.float().permute(0, 2, 1)          # (B, C, M)
            pooled = F.adaptive_avg_pool1d(t, self.max_tokens)  # (B, C, N)
            pooled = pooled.permute(0, 2, 1)                 # (B, N, C)
            x = self.proj(pooled.to(ct_latent.dtype))
            pos = torch.arange(x.shape[1], device=x.device)
            return self.norm(x + self.pos_embed(pos))
