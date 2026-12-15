# VGGT: Visual Geometry Grounded Transformer
# Jianyuan Wang et al. (CVPR 2025) - https://arxiv.org/abs/2503.11651

from collections import namedtuple
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn, arange, cat, linspace, meshgrid, stack
from torch.nn import (
    Module, ModuleList, Sequential, Parameter,
    Linear, RMSNorm, Conv2d, Upsample, GELU, SiLU, Identity
)

from einops import einsum, pack, rearrange, repeat, unpack
from einops.layers.torch import Rearrange

# constants

LinearNoBias = partial(Linear, bias = False)
upsample = partial(F.interpolate, mode = 'bilinear', align_corners = False)

# output

VGGTOutput = namedtuple('VGGTOutput', [
    'pose_enc',          # (b? s dp)
    'pose_enc_list',     # [(b? s dp)]
    'depth',             # (b? s h w dd)
    'depth_conf',        # (b? s h w)
    'world_points',      # (b? s h w dpt)
    'world_points_conf', # (b? s h w)
    'tracks',            # (b? s n 2)
    'track_list',        # [(b? s n 2)]
    'track_vis',         # (b? s n)
    'track_conf'         # (b? s n)
], defaults = (None,) * 10)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def last(arr):
    return arr[-1]

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def divisible_by(num, den):
    return (num % den) == 0

def pack_with_inverse(t, pattern):
    is_single = torch.is_tensor(t)
    packed, ps = pack([t] if is_single else t, pattern)

    def inverse(out, inv_pattern = None):
        unpacked = unpack(out, ps, default(inv_pattern, pattern))
        return unpacked[0] if is_single else unpacked

    return packed, inverse

def identity(t):
    return t

def l2norm(t):
    return F.normalize(t, dim = -1)

def inverse_log(y): # (...)
    return y.sign() * y.abs().expm1()

DEFAULT_POSE_SPEC = (
    (3, identity),  # translation
    (4, l2norm),    # rotation (unit quaternion)
    (2, F.softplus) # field of view
)

def expand_frame_tokens(
    tokens, # (2 ... d)
    batch,
    frames
):
    # index 0 anchors frame 0 as the world origin; index 1 is shared across remaining frames

    first, rest = tokens
    first = repeat(first, '... -> b 1 ...', b = batch)
    rest = repeat(rest, '... -> b s ...', b = batch, s = frames - 1)
    return cat((first, rest), dim = 1) # (b s ... d)

def bilinear_sample(
    fmap,                   # (b c h w)
    coords,                 # (b gh gw 2)
    padding_mode = 'border'
):
    h, w = fmap.shape[-2:]
    scale = fmap.new_tensor((2. / max(w - 1, 1), 2. / max(h - 1, 1)))
    grid = coords.to(fmap) * scale - 1.
    return F.grid_sample(fmap, grid, align_corners = True, padding_mode = padding_mode) # (b c gh gw)

def sample_points_2d(
    fmap,  # (b c h w)
    coords # (b n 2)
):
    coords = rearrange(coords, 'b n xy -> b n 1 xy')
    out = bilinear_sample(fmap, coords)
    return rearrange(out, 'b c n 1 -> b n c') # (b n c)

# 2d rotary

def rotate_half(
    x # (... d)
):
    x = rearrange(x, '... (d two) -> ... d two', two = 2)
    x1, x2 = x.unbind(dim = -1)
    x = stack((-x2, x1), dim = -1)
    return rearrange(x, '... d two -> ... (d two)')

def apply_rotary_emb(
    t,     # (b ... h n d)
    rotary # ((1 n d), (1 n d))
):
    cos, sin = rotary
    return (t * cos + rotate_half(t) * sin).type_as(t)

class Rotary2D(Module):
    def __init__(
        self,
        dim_head,
        freq_base = 100.
    ):
        super().__init__()
        assert divisible_by(dim_head, 4), 'dim_head must be divisible by 4 for 2D RoPE'

        half = dim_head // 2
        inv_freq = freq_base ** -(arange(0, half, 2, dtype = torch.float32) / half)
        self.register_buffer('inv_freq', inv_freq, persistent = False)

    def forward(
        self,
        gh,
        gw,
        num_special = 0
    ):
        device = self.inv_freq.device

        gy, gx = meshgrid(
            arange(1, gh + 1, device = device),
            arange(1, gw + 1, device = device),
            indexing = 'ij'
        )

        pos = stack((gy, gx), dim = -1).float()
        pos = rearrange(pos, 'gh gw yx -> (gh gw) yx')         # ((gh gw) 2)
        pos = F.pad(pos, (0, 0, num_special, 0))               # (n 2)

        ang = einsum(pos, self.inv_freq, 'n yx, d -> n yx d')
        ang = repeat(ang, 'n yx d -> 1 n (yx d two)', two = 2) # (1 n d)
        return ang.cos(), ang.sin()

# multihead attention residual
# https://arxiv.org/abs/2603.15031 (Attention Residuals, Kimi)
# https://arxiv.org/abs/2607.27230 (Multi-Head Attention Residuals, Luo et al.)

class MultiHeadAttentionResidual(Module):
    def __init__(
        self,
        dim,
        heads = 1
    ):
        super().__init__()
        assert heads >= 1 and divisible_by(dim, heads), 'dim must be divisible by heads'
        self.heads = heads

        self.norm = RMSNorm(dim)
        self.pseudo_queries = Parameter(torch.zeros(heads, dim)) # zero -> uniform mix

    def forward(
        self,
        history # [(b ... d)]
    ):
        values = stack(history)                                  # (l b ... d)
        keys = self.norm(values)

        sim = einsum(keys, self.pseudo_queries, 'l ... d, h d -> h ... l')
        attn = sim.softmax(dim = -1)                             # over depth

        values = rearrange(values, 'l ... (h c) -> l h ... c', h = self.heads)
        out = einsum(attn, values, 'h ... l, l h ... c -> ... h c')
        return rearrange(out, '... h c -> ... (h c)')            # (b ... d)

# film & transformer

class FiLM(Module):
    def __init__(
        self,
        dim,
        dim_cond = None
    ):
        super().__init__()
        dim_cond = default(dim_cond, dim)

        self.norm = RMSNorm(dim)

        proj = Linear(dim, dim * 2)
        self.to_scale_shift = Sequential(
            Linear(dim_cond, dim),
            SiLU(),
            proj
        )

        nn.init.zeros_(proj.weight)
        nn.init.zeros_(proj.bias)

    def forward(
        self,
        x,   # (b ... d)
        cond # (b ... dc)
    ):
        scale, shift = self.to_scale_shift(cond).chunk(2, dim = -1)
        return self.norm(x) * (scale + 1.) + shift

def FeedForward(
    dim,
    mult = 4.
):
    hidden = int(dim * mult)
    return Sequential(
        RMSNorm(dim),
        Linear(dim, hidden),
        GELU(),
        Linear(hidden, dim)
    )

class Attention(Module):
    def __init__(
        self,
        dim,
        *,
        heads = 16,
        dim_head = 64,
        qk_norm = True
    ):
        super().__init__()
        inner_dim = heads * dim_head
        self.scale = dim_head ** -0.5

        self.norm = RMSNorm(dim)
        self.q_norm = RMSNorm(dim_head) if qk_norm else Identity()
        self.k_norm = RMSNorm(dim_head) if qk_norm else Identity()

        self.to_q = LinearNoBias(dim, inner_dim)
        self.to_kv = LinearNoBias(dim, inner_dim * 2)
        self.to_out = LinearNoBias(inner_dim, dim)

        self.split_heads = Rearrange('... n (h d) -> ... h n d', h = heads)
        self.merge_heads = Rearrange('... h n d -> ... n (h d)')

    def forward(
        self,
        x,              # (b ... n d)
        context = None, # (b ... m d)
        rotary = None   # ((1 n dh), (1 n dh))
    ):
        x = self.norm(x)
        context = self.norm(context) if exists(context) else x

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim = -1)

        q, k, v = map(self.split_heads, (q, k, v)) # (b ... h n dh)
        q, k = self.q_norm(q), self.k_norm(k)

        if exists(rotary):
            q = apply_rotary_emb(q, rotary)
            k = apply_rotary_emb(k, rotary)

        out = F.scaled_dot_product_attention(q, k, v, scale = self.scale)

        out = self.merge_heads(out)                # (b ... n (h dh))
        return self.to_out(out)                    # (b ... n d)

def make_layer(
    dim,
    *,
    heads = 16,
    dim_head = 64,
    mlp_mult = 4.,
    qk_norm = True,
    attn_res = True,
    attn_res_heads = 1,
    first_layer = False
):
    return ModuleList([
        MultiHeadAttentionResidual(dim, heads = attn_res_heads) if (attn_res and not first_layer) else None,
        Attention(dim, heads = heads, dim_head = dim_head, qk_norm = qk_norm),
        MultiHeadAttentionResidual(dim, heads = attn_res_heads) if attn_res else None,
        FeedForward(dim, mult = mlp_mult)
    ])

def apply_residual(
    res,             # MultiHeadAttentionResidual | None
    history,         # [(b ... d)]
    fn,
    attn_res = True
):
    h = res(history) if exists(res) else last(history)
    out = fn(h)

    if attn_res:
        return h, [*history, out]

    return h, [out + h]

# alternating-attention multi-view backbone

class VGGTAggregator(Module):
    def __init__(
        self,
        *,
        patch_size = 14,
        dim = 1024,
        depth = 24,
        heads = 16,
        dim_head = 64,
        mlp_mult = 4.,
        channels = 3,
        num_register_tokens = 4,
        patch_embed = None,
        rope_freq = 100.,
        num_scales = 4,
        attn_res = True,
        attn_res_heads = 1
    ):
        super().__init__()
        assert depth >= 1 and num_scales >= 1

        ph, pw = self.patch_size = pair(patch_size)
        self.num_special = 1 + num_register_tokens
        self.attn_res = attn_res

        self.tap_indices = tuple(
            max(0, round((i + 1) * depth / num_scales) - 1)
            for i in range(num_scales)
        )

        patch_dim = channels * ph * pw
        self.patch_embed = default(patch_embed, Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = ph, p2 = pw),
            RMSNorm(patch_dim),
            Linear(patch_dim, dim),
            RMSNorm(dim)
        ))

        self.rope = Rotary2D(dim_head, freq_base = rope_freq) if exists(rope_freq) else None

        layer = partial(
            make_layer,
            dim,
            heads = heads,
            dim_head = dim_head,
            mlp_mult = mlp_mult,
            attn_res = attn_res,
            attn_res_heads = attn_res_heads
        )

        self.layers = ModuleList([
            ModuleList([layer(first_layer = idx == 0), layer()])
            for idx in range(depth)
        ])

        self.final_attn_res = MultiHeadAttentionResidual(dim, heads = attn_res_heads) if attn_res else None

        self.camera_token = Parameter(torch.randn(2, dim))
        self.register_tokens = Parameter(torch.randn(2, num_register_tokens, dim))

    def forward(
        self,
        images # (b s c h w)
    ):
        b, s, _, h, w = images.shape
        ph, pw = self.patch_size
        assert divisible_by(h, ph) and divisible_by(w, pw), 'image dimensions must be divisible by patch_size'

        # patch embedding

        frames, unpack_frames = pack_with_inverse(images, '* c h w')
        tokens = self.patch_embed(frames)                                    # ((b s) p d)
        tokens = unpack_frames(tokens, '* p d')                              # (b s p d)

        # prepend frame-0 anchored camera and register tokens

        cam = expand_frame_tokens(self.camera_token, b, s)                   # (b s d)
        regs = expand_frame_tokens(self.register_tokens, b, s)               # (b s r d)
        x, unpack_tokens = pack_with_inverse((cam, regs, tokens), 'b s * d') # (b s n d)

        # 2d rotary embeddings shared per frame and tiled across views

        frame_rotary = global_rotary = None
        if exists(self.rope):
            frame_rotary = self.rope(h // ph, w // pw, num_special = self.num_special)
            global_rotary = tuple(
                repeat(t, '1 n d -> 1 (s n) d', s = s)
                for t in frame_rotary
            )

        # alternating frame and global attention

        history = [x]
        taps = dict()
        pending_frame = dict()
        tap_set = set(self.tap_indices)

        for idx, (frame_layer, global_layer) in enumerate(self.layers):
            frame_attn_res, frame_attn, frame_ff_res, frame_ff = frame_layer
            global_attn_res, global_attn, global_ff_res, global_ff = global_layer

            run_frame_attn = partial(frame_attn, rotary = frame_rotary)

            def run_global_attn(h):
                h, unpack_global = pack_with_inverse(h, 'b * d')
                return unpack_global(global_attn(h, rotary = global_rotary))

            prev_global_out, history = apply_residual(frame_attn_res, history, run_frame_attn, self.attn_res)

            if (idx - 1) in pending_frame:
                taps[idx - 1] = cat((pending_frame[idx - 1], prev_global_out), dim = -1) # (b s n (2 d))

            _, history = apply_residual(frame_ff_res, history, frame_ff, self.attn_res)

            frame_out, history = apply_residual(global_attn_res, history, run_global_attn, self.attn_res)
            _, history = apply_residual(global_ff_res, history, global_ff, self.attn_res)

            if idx in tap_set:
                pending_frame[idx] = frame_out

        # final attention residual over all depth outputs

        x = self.final_attn_res(history) if exists(self.final_attn_res) else last(history)
        last_idx = len(self.layers) - 1
        taps[last_idx] = cat((pending_frame[last_idx], x), dim = -1)                     # (b s n (2 d))

        # unpack multi-scale patch tokens and final camera tokens

        unpacked = [unpack_tokens(taps[i]) for i in self.tap_indices]
        multi_scale = [tokens for _, _, tokens in unpacked]                    # [(b s p (2 d))]
        camera_tokens, _, _ = last(unpacked)                                   # (b s (2 d))

        return multi_scale, camera_tokens

# camera head (iterative FiLM pose refinement)

class CameraHead(Module):
    def __init__(
        self,
        dim_in,
        depth = 4,
        heads = 16,
        dim_head = None,
        mlp_mult = 4.,
        iters = 4,
        pose_spec = DEFAULT_POSE_SPEC,
        attn_res = True,
        attn_res_heads = 1
    ):
        super().__init__()
        self.iters = iters
        self.attn_res = attn_res
        self.pose_dims, self.pose_acts = zip(*pose_spec)

        dim_pose = sum(self.pose_dims)
        dim_head = default(dim_head, dim_in // heads)
        dim_mid = dim_in // 2

        self.film = FiLM(dim_in, dim_cond = dim_pose)

        layer = partial(
            make_layer,
            dim_in,
            heads = heads,
            dim_head = dim_head,
            mlp_mult = mlp_mult,
            attn_res = attn_res,
            attn_res_heads = attn_res_heads
        )

        self.layers = ModuleList([
            layer(first_layer = idx == 0)
            for idx in range(depth)
        ])

        self.final_attn_res = MultiHeadAttentionResidual(dim_in, heads = attn_res_heads) if attn_res else None
        self.empty_pose = Parameter(torch.zeros(dim_pose))

        self.to_delta = Sequential(
            RMSNorm(dim_in),
            Linear(dim_in, dim_mid),
            GELU(),
            Linear(dim_mid, dim_pose)
        )

    def forward(
        self,
        camera_tokens # (b s d)
    ):
        b, s, _ = camera_tokens.shape
        empty_pose = repeat(self.empty_pose, 'd -> b s d', b = b, s = s) # (b s dp)

        # iterative FiLM-conditioned pose refinement

        pred = None
        preds = []

        for _ in range(self.iters):
            cond = pred.detach() if exists(pred) else empty_pose
            x = self.film(camera_tokens, cond)                           # (b s d)
            history = [x]

            for attn_res, attn, ff_res, ff in self.layers:
                _, history = apply_residual(attn_res, history, attn, self.attn_res)
                _, history = apply_residual(ff_res, history, ff, self.attn_res)

            # final attention residual before out norm and pose delta

            x = self.final_attn_res(history) if exists(self.final_attn_res) else last(history)

            delta = self.to_delta(x)                                     # (b s dp)
            pred = pred + delta if exists(pred) else delta

            # project each pose component onto its manifold

            parts = pred.split(self.pose_dims, dim = -1)
            pose = cat([act(part) for part, act in zip(parts, self.pose_acts)], dim = -1) # (b s dp)
            preds.append(pose)

        return preds # [(b s dp)]

# multi-scale dense head (depth, world points, tracking features)

class DenseHead(Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        *,
        patch_size = 14,
        dim_hidden = 256,
        num_scales = 4,
        activation = identity,
        with_conf = True,
        down_ratio = 1
    ):
        super().__init__()
        self.patch_size = pair(patch_size)
        self.activation = activation
        self.down_ratio = down_ratio

        self.projs = ModuleList([
            Sequential(
                RMSNorm(dim_in),
                Linear(dim_in, dim_hidden)
            )
            for _ in range(num_scales)
        ])

        dim_up = dim_hidden // 2

        self.decoder = Sequential(
            Conv2d(dim_hidden * num_scales, dim_hidden, 3, padding = 1),
            GELU(),
            Conv2d(dim_hidden, dim_hidden, 3, padding = 1),
            GELU(),
            Upsample(scale_factor = 2., mode = 'bilinear', align_corners = False),
            Conv2d(dim_hidden, dim_up, 3, padding = 1),
            GELU(),
            Conv2d(dim_up, dim_up, 3, padding = 1),
            GELU()
        )

        self.to_out = Conv2d(dim_up, dim_out, 1)
        self.to_conf = Conv2d(dim_up, 1, 1) if with_conf else None

    def forward(
        self,
        multi_scale_tokens, # [(b s p d)]
        image_size          # (h w)
    ):
        h, w = image_size
        ph, pw = self.patch_size
        gh, gw = h // ph, w // pw
        out_size = (h // self.down_ratio, w // self.down_ratio)
        b, s = multi_scale_tokens[0].shape[:2]

        grids = [
            rearrange(proj(t), 'b s (gh gw) d -> (b s) d gh gw', gh = gh, gw = gw)
            for t, proj in zip(multi_scale_tokens, self.projs)
        ]

        x = cat(grids, dim = 1)          # ((b s) (k dh) gh gw)
        x = self.decoder(x)              # ((b s) du (2 gh) (2 gw))
        x = upsample(x, size = out_size) # ((b s) du h' w')

        out = self.to_out(x)             # ((b s) c h' w')
        out = rearrange(out, '(b s) c h w -> b s h w c', b = b, s = s)
        out = self.activation(out)       # (b s h' w' c)

        if not exists(self.to_conf):
            return out

        conf = self.to_conf(x)           # ((b s) 1 h' w')
        conf = rearrange(conf, '(b s) 1 h w -> b s h w', b = b, s = s)
        return out, 1. + conf.exp()      # (b s h' w' c), (b s h' w')

# point tracking head (iterative correlation pyramid + factored spatio-temporal transformer)

class TrackHead(Module):
    def __init__(
        self,
        dim_in,
        *,
        patch_size = 14,
        dim_hidden = 128,
        num_scales = 4,
        depth = 4,
        heads = 8,
        dim_head = None,
        mlp_mult = 4.,
        iters = 4,
        stride = 2,
        corr_levels = 4,
        corr_radius = 3,
        attn_res = True,
        attn_res_heads = 1
    ):
        super().__init__()
        self.iters = iters
        self.stride = stride
        self.corr_levels = corr_levels
        self.attn_res = attn_res

        dim_head = default(dim_head, dim_hidden // heads)
        corr_window = 2 * corr_radius + 1
        corr_dim = corr_levels * (corr_window ** 2)

        self.to_fmaps = DenseHead(
            dim_in,
            dim_hidden,
            patch_size = patch_size,
            dim_hidden = dim_hidden,
            num_scales = num_scales,
            activation = RMSNorm(dim_hidden),
            with_conf = False,
            down_ratio = stride
        )

        self.to_corr_emb = Sequential(
            Linear(corr_dim, dim_hidden),
            GELU(),
            Linear(dim_hidden, dim_hidden)
        )
        self.to_flow_emb = Sequential(
            Linear(2, dim_hidden),
            GELU(),
            Linear(dim_hidden, dim_hidden)
        )
        self.to_tokens = Linear(dim_hidden * 3, dim_hidden)

        layer = partial(
            make_layer,
            dim_hidden,
            heads = heads,
            dim_head = dim_head,
            mlp_mult = mlp_mult,
            attn_res = attn_res,
            attn_res_heads = attn_res_heads
        )

        self.layers = ModuleList([
            ModuleList([layer(first_layer = idx == 0), layer()])
            for idx in range(depth)
        ])

        self.final_attn_res = MultiHeadAttentionResidual(dim_hidden, heads = attn_res_heads) if attn_res else None
        self.out_norm = RMSNorm(dim_hidden)

        self.to_delta_coord = Linear(dim_hidden, 2)
        self.to_delta_feat = Linear(dim_hidden, dim_hidden)
        self.to_vis_conf = Linear(dim_hidden, 2)

        span = linspace(-corr_radius, corr_radius, corr_window)
        dx, dy = meshgrid(span, span, indexing = 'xy')
        delta = stack((dx, dy), dim = -1)
        delta = rearrange(delta, 'ky kx xy -> 1 ky kx xy') # (1 k k 2)
        self.register_buffer('delta', delta, persistent = False)

    def sample_corr(
        self,
        pyramid,     # [(b s d hl wl)]
        track_feats, # (b s n d)
        coords       # (b s n 2)
    ):
        b, s, n, c = track_feats.shape
        delta = self.delta.to(coords)

        out = []
        for lvl, fmap in enumerate(pyramid):
            corrs = einsum(track_feats, fmap, 'b s n c, b s c h w -> b s n h w') * (c ** -0.5)
            corrs = rearrange(corrs, 'b s n h w -> (b s n) 1 h w')

            center = rearrange(coords / (2 ** lvl), 'b s n xy -> (b s n) 1 1 xy')
            sampled = bilinear_sample(corrs, center + delta, padding_mode = 'zeros') # ((b s n) 1 k k)
            sampled = rearrange(sampled, '(b s n) 1 ky kx -> b s n (ky kx)', b = b, s = s, n = n)

            out.append(sampled)

        return cat(out, dim = -1) # (b s n (l k k))

    def forward(
        self,
        multi_scale_tokens, # [(b s p d)]
        image_size,         # (h w)
        query_points        # (b n 2)
    ):
        fmaps = self.to_fmaps(multi_scale_tokens, image_size)        # (b s h' w' dh)
        fmaps = rearrange(fmaps, 'b s h w c -> b s c h w')           # (b s dh h' w')
        s = fmaps.shape[1]

        query_coords = query_points.to(fmaps) / self.stride          # (b n 2)
        anchor = rearrange(query_coords, 'b n xy -> b 1 n xy')       # (b 1 n 2)
        coords = repeat(query_coords, 'b n xy -> b s n xy', s = s)   # (b s n 2)

        query_feats = sample_points_2d(fmaps[:, 0], query_coords)    # (b n dh)
        track_feats = repeat(query_feats, 'b n d -> b s n d', s = s) # (b s n dh)

        # multi-scale feature pyramid

        pyramid = [fmaps]
        for _ in range(self.corr_levels - 1):
            pooled, unpack_pooled = pack_with_inverse(last(pyramid), '* c h w')
            pooled = F.avg_pool2d(pooled, 2, 2, ceil_mode = True)
            pyramid.append(unpack_pooled(pooled))

        # iterative point refinement

        max_scale = max(image_size)
        track_list = []

        for _ in range(self.iters):
            coords = coords.detach()

            corr = self.sample_corr(pyramid, track_feats, coords) # (b s n (l k k))
            corr_emb = self.to_corr_emb(corr)                     # (b s n dh)

            flow = (coords - anchor) / max_scale                  # (b s n 2)
            flow_emb = self.to_flow_emb(flow)                     # (b s n dh)

            x = cat((track_feats, corr_emb, flow_emb), dim = -1)  # (b s n (3 dh))
            x = self.to_tokens(x)                                 # (b s n dh)
            history = [x]

            for time_layer, space_layer in self.layers:
                time_attn_res, time_attn, time_ff_res, time_ff = time_layer
                space_attn_res, space_attn, space_ff_res, space_ff = space_layer

                def run_time_attn(h):
                    h = rearrange(h, 'b s n d -> b n s d')
                    return rearrange(time_attn(h), 'b n s d -> b s n d')

                _, history = apply_residual(time_attn_res, history, run_time_attn, self.attn_res)
                _, history = apply_residual(time_ff_res, history, time_ff, self.attn_res)
                _, history = apply_residual(space_attn_res, history, space_attn, self.attn_res)
                _, history = apply_residual(space_ff_res, history, space_ff, self.attn_res)

            # final attention residual before out norm

            x = self.final_attn_res(history) if exists(self.final_attn_res) else last(history)

            x = self.out_norm(x)
            track_feats = track_feats + self.to_delta_feat(x)

            # pin frame 0 coordinates to the original query points

            coords = coords + self.to_delta_coord(x)
            coords = cat((anchor, coords[:, 1:]), dim = 1)        # (b s n 2)
            track_list.append(coords * self.stride)

        vis, conf = self.to_vis_conf(track_feats).sigmoid().unbind(dim = -1) # (b s n), (b s n)
        return track_list, vis, conf

# VGGT

class VGGT(Module):
    def __init__(
        self,
        *,
        patch_size = 14,
        dim = 1024,
        depth = 24,
        heads = 16,
        dim_head = 64,
        mlp_mult = 4.,
        channels = 3,
        num_register_tokens = 4,
        patch_embed = None,
        rope_freq = 100.,
        num_scales = 4,
        attn_res = True,
        attn_res_heads = 1,
        dense_dim = 256,
        dim_depth = 1,
        dim_point = 3,
        pose_spec = DEFAULT_POSE_SPEC,
        camera_depth = 4,
        camera_iters = 4,
        track_dim = 128,
        track_depth = 4,
        track_iters = 4,
        enable_camera = True,
        enable_depth = True,
        enable_point = True,
        enable_track = True
    ):
        super().__init__()
        dim_in = 2 * dim

        self.aggregator = VGGTAggregator(
            patch_size = patch_size,
            dim = dim,
            depth = depth,
            heads = heads,
            dim_head = dim_head,
            mlp_mult = mlp_mult,
            channels = channels,
            num_register_tokens = num_register_tokens,
            patch_embed = patch_embed,
            rope_freq = rope_freq,
            num_scales = num_scales,
            attn_res = attn_res,
            attn_res_heads = attn_res_heads
        )

        self.camera_head = CameraHead(
            dim_in,
            depth = camera_depth,
            heads = heads,
            mlp_mult = mlp_mult,
            iters = camera_iters,
            pose_spec = pose_spec,
            attn_res = attn_res,
            attn_res_heads = attn_res_heads
        ) if enable_camera else None

        self.depth_head = DenseHead(
            dim_in,
            dim_depth,
            patch_size = patch_size,
            dim_hidden = dense_dim,
            num_scales = num_scales,
            activation = torch.exp
        ) if enable_depth else None

        self.point_head = DenseHead(
            dim_in,
            dim_point,
            patch_size = patch_size,
            dim_hidden = dense_dim,
            num_scales = num_scales,
            activation = inverse_log
        ) if enable_point else None

        self.track_head = TrackHead(
            dim_in,
            patch_size = patch_size,
            dim_hidden = track_dim,
            num_scales = num_scales,
            depth = track_depth,
            mlp_mult = mlp_mult,
            iters = track_iters,
            attn_res = attn_res,
            attn_res_heads = attn_res_heads
        ) if enable_track else None

    def forward(
        self,
        images,             # (b? s c h w)
        query_points = None # (b? n 2)
    ):
        # pack leading batch dimensions

        if exists(query_points):
            assert images.shape[:-4] == query_points.shape[:-2], 'query_points batch dimensions must match images'
            query_points, _ = pack_with_inverse(query_points, '* n xy')

        images, unpack_batch = pack_with_inverse(images, '* s c h w')

        image_size = images.shape[-2:]
        multi_scale, camera_tokens = self.aggregator(images)

        # decode enabled heads and unpack back to original batch shape

        out = dict()

        if exists(self.camera_head):
            pose_enc_list = self.camera_head(camera_tokens)
            pose_enc_list = [unpack_batch(t, '* s d') for t in pose_enc_list]
            out.update(
                pose_enc = last(pose_enc_list),
                pose_enc_list = pose_enc_list
            )

        if exists(self.depth_head):
            depth, depth_conf = self.depth_head(multi_scale, image_size)
            out.update(
                depth = unpack_batch(depth, '* s h w d'),
                depth_conf = unpack_batch(depth_conf, '* s h w')
            )

        if exists(self.point_head):
            world_points, world_points_conf = self.point_head(multi_scale, image_size)
            out.update(
                world_points = unpack_batch(world_points, '* s h w d'),
                world_points_conf = unpack_batch(world_points_conf, '* s h w')
            )

        if exists(self.track_head) and exists(query_points):
            track_list, track_vis, track_conf = self.track_head(multi_scale, image_size, query_points)
            track_list = [unpack_batch(t, '* s n xy') for t in track_list]
            out.update(
                tracks = last(track_list),
                track_list = track_list,
                track_vis = unpack_batch(track_vis, '* s n'),
                track_conf = unpack_batch(track_conf, '* s n')
            )

        return VGGTOutput(**out)
