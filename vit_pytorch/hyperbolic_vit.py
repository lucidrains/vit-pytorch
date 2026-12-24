from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn, Tensor
from torch.nn import Module, ModuleList, Parameter
import torch.nn.functional as F

from einops import rearrange, reduce, einsum
from einops.layers.torch import Rearrange

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def divisible_by(numer, denom):
    return (numer % denom) == 0

def as_sqrt(val: float | Tensor) -> float | Tensor:
    return val.sqrt() if torch.is_tensor(val) else math.sqrt(val)

def compute_dtype(t: Tensor) -> torch.dtype:
    return torch.float32 if t.dtype in (torch.float16, torch.bfloat16) else t.dtype

def inv_softplus(x: float) -> float:
    assert x > 0., f'initial curvature must be positive, got {x}'
    return x + math.log(-math.expm1(-x)) if x < 20. else float(x)

def asinh_over_x(x: Tensor) -> Tensor:
    near_zero = x.abs() < 1e-3
    safe_x = torch.where(near_zero, torch.ones_like(x), x)
    x_sq = x.square()
    taylor = 1. - x_sq / 6. + (3. / 40.) * x_sq.square()
    return torch.where(near_zero, taylor, safe_x.asinh() / safe_x)

def posemb_sincos_2d(h: int, w: int, dim: int, temperature = 10000) -> Tensor:
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing = 'ij')
    assert divisible_by(dim, 4), 'feature dimension must be multiple of 4 for sincos emb'
    omega = torch.arange(dim // 4) / max(dim // 4 - 1, 1)
    omega = 1. / (temperature ** omega)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim = 1)
    return pe * (dim ** -0.5)

# hyperboloid H^d_c primitives (X = (sqrt(1/c + ||x||^2), x); smooth down to flat limit c -> 0+)

def minkowski_hyp_term(x_sq: Tensor, y_sq: Tensor, c: float | Tensor) -> Tensor:
    u_x = (1. + c * x_sq).sqrt()
    u_y = (1. + c * y_sq).sqrt()
    return (x_sq + y_sq + c * x_sq * y_sq) / (1. + u_x * u_y)

def lorentz_sq_to_geodesic(dist_sq: Tensor, c: float | Tensor, eps = 1e-6) -> Tensor:
    d_l = (dist_sq.clamp(min = 0.) + eps).sqrt()
    return d_l * asinh_over_x(0.5 * as_sqrt(c) * d_l)

def antipodal_minkowski_sim(x: Tensor, y: Tensor, curvature: float | Tensor = 1., eps = 1e-6) -> Tensor:
    """ origin-reflection geodesic antipodal similarity: d_H(X, Y^-) - d_H(X, Y) """
    orig_dtype = x.dtype
    dtype = compute_dtype(x)
    x, y = x.to(dtype), y.to(dtype)
    c = curvature.to(dtype) if torch.is_tensor(curvature) else float(curvature)

    if y.ndim == 2:
        x_sq = reduce(x.square(), '... d -> ... 1', 'sum')
        y_sq = reduce(y.square(), 'm d -> m', 'sum')
        dot = F.linear(x, y)
    else:
        x_sq = reduce(x.square(), '... i d -> ... i 1', 'sum')
        y_sq = reduce(y.square(), '... j d -> ... 1 j', 'sum')
        dot = einsum(x, y, '... i d, ... j d -> ... i j')

    two_hyp = 2. * minkowski_hyp_term(x_sq, y_sq, c)
    two_dot = 2. * dot
    d_plus = lorentz_sq_to_geodesic(two_hyp + two_dot, c, eps)
    d_minus = lorentz_sq_to_geodesic(two_hyp - two_dot, c, eps)
    return (d_plus - d_minus).to(orig_dtype)

def lorentz_lerp(a: Tensor, b: Tensor, t: float | Tensor, curvature: float | Tensor = 1.) -> Tensor:
    orig_dtype = a.dtype
    dtype = compute_dtype(a)
    a, b = a.to(dtype), b.to(dtype)
    t = t.to(dtype) if torch.is_tensor(t) else float(t)
    c = curvature.to(dtype) if torch.is_tensor(curvature) else float(curvature)

    out = a.lerp(b, t)

    if torch.is_tensor(c) or c != 0.:
        a_sq = reduce(a.square(), '... d -> ... 1', 'sum')
        b_sq = reduce(b.square(), '... d -> ... 1', 'sum')
        dot = reduce(a * b, '... d -> ... 1', 'sum')
        d_sq = (2. * (minkowski_hyp_term(a_sq, b_sq, c) - dot)).clamp(min = 0.)

        t_prod = t * (1. - t)
        t_prod = t_prod.clamp(min = 0.) if torch.is_tensor(t_prod) else max(t_prod, 0.)
        out = out / (1. + c * t_prod * d_sq).sqrt()

    return out.to(orig_dtype)

# modules

class Curvature(Module):
    def __init__(self, init: float = 0.2, *, learned = True, dim: int | None = None, eps = 1e-6):
        super().__init__()
        assert init >= 0., f'curvature must be non-negative, got {init}'
        self.init_value = float(init)
        self.learned = learned
        self.eps = eps

        if learned:
            assert init > eps, f'learned curvature ({init}) must exceed eps ({eps})'
            shape = (dim,) if exists(dim) else ()
            self.raw = Parameter(torch.full(shape, inv_softplus(float(init) - eps)))

    def forward(self) -> float | Tensor:
        return F.softplus(self.raw) + self.eps if self.learned else self.init_value

class CenterNorm(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim / (dim - 1) if dim > 1 else 1.
        self.gamma = Parameter(torch.ones(dim))
        self.beta = Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        x = x - x.mean(dim = -1, keepdim = True)
        return x * (self.scale * self.gamma) + self.beta

class Scale(Module):
    def __init__(self, dim: int, init = 1., scale = 1.):
        super().__init__()
        self.scale = Parameter(torch.ones(dim) * scale)
        self.forward_scale = init / scale

    def forward(self) -> Tensor:
        return self.scale * self.forward_scale

class MinkowskiLinear(Module):
    def __init__(self, dim: int, dim_out: int, *, curvature: Curvature, bias = True, eps = 1e-6):
        super().__init__()
        self.curvature = curvature
        self.eps = eps
        self.base_out_scale = math.sqrt(dim / (2. * dim_out))

        self.weight = Parameter(torch.randn(dim_out, dim) * (dim ** -0.5))
        self.bias = Parameter(torch.zeros(dim_out)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        c = self.curvature()
        out = antipodal_minkowski_sim(x, self.weight, c, eps = self.eps) * (self.base_out_scale * as_sqrt(1. + 0.5 * c))
        return out + self.bias if exists(self.bias) else out

# attention & feedforward

class Attention(Module):
    def __init__(
        self,
        dim: int,
        *,
        heads = 8,
        dim_head = 64,
        curvature: Curvature,
        attn_curvature: Curvature,
        dropout = 0.,
        eps = 1e-6
    ):
        super().__init__()
        self.norm = CenterNorm(dim)
        self.head_radius_scale = math.sqrt(heads)
        self.attn_curvature = attn_curvature
        self.eps = eps

        dim_inner = dim_head * heads
        Linear_ = partial(MinkowskiLinear, curvature = curvature, eps = eps)

        self.to_q = Linear_(dim, dim_inner)
        self.to_k = Linear_(dim, dim_inner)
        self.to_v = Linear_(dim, dim_inner)

        attn_init = math.sqrt((1. + 0.5 * attn_curvature.init_value) * dim_head / 2.)
        self.attn_scale = Scale(heads, attn_init, dim ** -0.5)
        self.dropout = nn.Dropout(dropout)

        self.split_heads = Rearrange('b n (h d) -> b h n d', h = heads)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        self.to_out = Linear_(dim_inner, dim)

    def forward(self, x: Tensor, value_residual: Tensor | None = None):
        x = self.norm(x)
        q, k, v = (self.split_heads(proj(x)) * self.head_radius_scale for proj in (self.to_q, self.to_k, self.to_v))

        c = self.attn_curvature()
        c_4d = rearrange(c, 'h -> 1 h 1 1') if (torch.is_tensor(c) and c.ndim == 1) else c

        if exists(value_residual):
            v = lorentz_lerp(v, value_residual, 0.5, c_4d)

        sim = antipodal_minkowski_sim(q, k, c_4d, eps = self.eps)
        sim = sim * rearrange(self.attn_scale().abs(), 'h -> 1 h 1 1')

        attn = self.dropout(sim.softmax(dim = -1))
        out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

        out = self.to_out(self.merge_heads(out) / self.head_radius_scale)
        return out, v

class FeedForward(Module):
    def __init__(self, dim: int, dim_inner: int, *, curvature: Curvature, dropout = 0., eps = 1e-6):
        super().__init__()
        dim_inner = int(dim_inner * 2 / 3)
        self.norm = CenterNorm(dim)
        self.gate_scale = math.sqrt(dim_inner)
        self.dropout = nn.Dropout(dropout)

        Linear_ = partial(MinkowskiLinear, curvature = curvature, eps = eps)

        self.to_hidden = Linear_(dim, dim_inner)
        self.to_gate = Linear_(dim, dim_inner)
        self.to_out = Linear_(dim_inner, dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        hidden = self.to_hidden(x)
        gate = self.to_gate(x) * self.gate_scale
        return self.to_out(self.dropout(F.silu(gate) * hidden))

# hyperbolic geodesic antipodal ViT

class hViT(Module):
    """ Pure hyperbolic ViT using origin-reflection geodesic antipodal similarity throughout on H^d_c """

    def __init__(
        self,
        *,
        image_size,
        patch_size,
        num_classes: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        channels = 3,
        dim_head = 64,
        dropout = 0.,
        curvature = 0.2,
        learned_curvature = True,
        add_value_residual = True,
        eps = 1e-6
    ):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert divisible_by(image_height, patch_height) and divisible_by(image_width, patch_width), 'Image dimensions must be divisible by the patch size.'

        patch_dim = channels * patch_height * patch_width
        self.add_value_residual = add_value_residual
        self.eps = eps

        self.embed_curvature = Curvature(curvature, learned = learned_curvature)

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            CenterNorm(patch_dim),
            MinkowskiLinear(patch_dim, dim, curvature = self.embed_curvature, eps = eps),
        )

        self.register_buffer(
            'pos_embedding',
            posemb_sincos_2d(image_height // patch_height, image_width // patch_width, dim),
            persistent = False
        )

        alpha_init = 1. / depth
        self.layers = ModuleList([])

        for _ in range(depth):
            layer_curv = Curvature(curvature, learned = learned_curvature)
            attn_curv = Curvature(curvature, learned = learned_curvature, dim = heads if learned_curvature else None)

            self.layers.append(ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, curvature = layer_curv, attn_curvature = attn_curv, dropout = dropout, eps = eps),
                FeedForward(dim, mlp_dim, curvature = layer_curv, dropout = dropout, eps = eps),
                Scale(dim, alpha_init, dim ** -0.5),
                Scale(dim, alpha_init, dim ** -0.5),
                layer_curv
            ]))

        self.final_norm = CenterNorm(dim)
        self.logit_curvature = Curvature(curvature, learned = learned_curvature)
        self.class_prototypes = Parameter(torch.randn(num_classes, dim) * (dim ** -0.5))

        logit_init = math.sqrt((1. + 0.5 * curvature) * dim / 2.)
        self.logit_scale = Scale(num_classes, logit_init, dim ** -0.5)

    def forward(self, images: Tensor) -> Tensor:
        tokens = self.to_patch_embedding(images)
        tokens = lorentz_lerp(tokens, self.pos_embedding.to(tokens.dtype), 0.5, self.embed_curvature())

        first_values = None

        for attn, ff, attn_scale, ff_scale, layer_curv in self.layers:
            c = layer_curv()

            attn_out, values = attn(tokens, value_residual = first_values if self.add_value_residual else None)
            first_values = default(first_values, values)
            tokens = lorentz_lerp(tokens, attn_out, attn_scale(), c)

            tokens = lorentz_lerp(tokens, ff(tokens), ff_scale(), c)

        pooled = reduce(self.final_norm(tokens), 'b n d -> b d', 'mean')
        logits = antipodal_minkowski_sim(pooled, self.class_prototypes, self.logit_curvature(), eps = self.eps)
        return logits * self.logit_scale().abs()

# quick test

if __name__ == '__main__':
    v = hViT(
        image_size = 256,
        patch_size = 16,
        num_classes = 1000,
        dim = 512,
        depth = 6,
        heads = 8,
        mlp_dim = 1024
    )

    images = torch.randn(2, 3, 256, 256)
    logits = v(images)
    assert logits.shape == (2, 1000)
