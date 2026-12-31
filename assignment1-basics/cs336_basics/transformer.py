import torch
import torch.nn as nn
from einops import einsum

"""
class Square(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x  ** 2


layer = Square()

x = torch.tensor([1. , 2., 3.], device="mps")
"""

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        w = torch.empty((out_features, in_features), device=device, dtype=dtype)
        mean = 0
        variance = 2 / (in_features + out_features)
        std = variance**0.5
        self.W = nn.Parameter(torch.nn.init.trunc_normal_(w, mean, std, -3*std, 3*std))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return einsum(X, self.W, "... d_in, d_out d_in -> ... d_out")

class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        e = torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        mean = 0
        std = 1
        self.E = nn.Parameter(torch.nn.init.trunc_normal_(e, mean, std, -3, 3))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.E[X]

class RMSNorm(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        g = torch.ones(num_features, device=device, dtype=dtype)
        self.G = nn.Parameter(g)
        self.eps = eps

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        orig_dtype = X.dtype
        X = X.to(torch.float32)
        normed = X * torch.rsqrt(torch.mean(torch.square(X), dim=-1, keepdim=True) + self.eps) * self.G
        return normed.to(orig_dtype)

class SiLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X * torch.sigmoid(X)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.activation = SiLU()
        self.W1 = Linear(in_features=d_model, out_features=d_ff, device=device, dtype=dtype)
        self.W2 = Linear(in_features=d_ff, out_features=d_model, device=device, dtype=dtype)
        self.W3 = Linear(in_features=d_model, out_features=d_ff, device=device, dtype=dtype)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.W2((self.activation(self.W1(X))) * (self.W3(X)))

class RotaryPositionalEmbeddding(nn.Module):
    def __init__(self):
        super().__init__()