# e2e-ttt - https://arxiv.org/abs/2512.23675

from __future__ import annotations
from math import prod
from fnmatch import fnmatch
from functools import partial
from contextlib import nullcontext

import torch
from torch import nn, cat, stack
from torch.nn import Module, Parameter, Linear, Conv1d, Conv2d, Conv3d, RMSNorm, GELU, Sequential
import torch.nn.functional as F
from torch.func import functional_call, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from einops import einsum, rearrange, reduce, repeat, pack, unpack

# constants

CONV_FNS = {
    Conv1d: F.conv1d,
    Conv2d: F.conv2d,
    Conv3d: F.conv3d
}

CONV_TYPES = tuple(CONV_FNS)
FAST_WEIGHT_TYPES = (Linear, *CONV_TYPES)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def transpose(
    t # (... i j)
):
    return rearrange(t, '... i j -> ... j i') # (... j i)

def pad_right_ndim_to(
    t, # (b ...)
    ndims
):
    if t.ndim >= ndims:
        return t
    return t[(...,) + (None,) * (ndims - t.ndim)]

def clip_grad_norm(
    g,       # (b ...)
    max_norm
):
    norm = rearrange(g, 'b ... -> b (...)').norm(dim = -1) # (b)
    scale = max_norm / norm.clamp(min = max_norm)          # (b)
    return g * pad_right_ndim_to(scale, g.ndim)            # (b ...)

# pytree & sequence helpers

def first_tensor(tree):
    leaves, _ = tree_flatten(tree)
    return next((t for t in leaves if torch.is_tensor(t)), None)

def is_per_frame_output(out, seq_len):
    t = first_tensor(out)
    return exists(t) and t.ndim >= 3 and t.shape[1] == seq_len

def detach_tree(tree):
    return tree_map(lambda t: t.detach() if torch.is_tensor(t) else t, tree)

def slice_seq(tree, start):
    if start == 0:
        return tree
    return tree_map(lambda t: t[:, start:] if torch.is_tensor(t) else t, tree)

def combine_seq(trees, fn):
    flat_list, specs = zip(*(tree_flatten(t) for t in trees))
    combined = [
        fn(leaves, dim = 1) if torch.is_tensor(leaves[0]) else leaves[0]
        for leaves in zip(*flat_list)
    ]
    return tree_unflatten(combined, specs[0])

def iter_chunks(
    x, # (b ... t ...)
    seq_dim,
    chunk_size,
    chunk_overlap
):
    num_steps = x.shape[seq_dim]

    if not exists(chunk_size):
        for idx, frame in enumerate(x.unbind(dim = seq_dim)):
            yield frame, 0, idx == (num_steps - 1)
        return

    stride = chunk_size - chunk_overlap
    start = prev_end = 0

    while True:
        end = min(start + chunk_size, num_steps)
        is_last = end >= num_steps
        yield x.narrow(seq_dim, start, end - start), prev_end - start, is_last

        if is_last:
            break

        prev_end = end
        start += stride

# muon

def newtonschulz5(
    t, # (b o i ...)
    steps = 5,
    eps = 1e-7,
    coefs = (3.4445, -4.7750, 2.0315)
):
    if t.ndim < 3:
        return t, False

    t, ps = pack([t], 'b o *') # (b o (i ...))

    rows, cols = t.shape[-2:]
    should_transpose = rows > cols

    if should_transpose:
        t = transpose(t)

    # quintic newton-schulz orthogonalization

    t = t / t.norm(dim = (-1, -2), keepdim = True).clamp(min = eps)

    a, b, c = coefs

    for _ in range(steps):
        A = t @ transpose(t)
        B = b * A + c * A @ A
        t = a * t + B @ t

    if should_transpose:
        t = transpose(t)

    t, = unpack(t, ps, 'b o *') # (b o i ...)

    return t, True

# fast-weight modules

class LowRankModule(Module):
    def __init__(
        self,
        module, # Linear | Conv1d | Conv2d | Conv3d
        rank
    ):
        super().__init__()
        out_dim, *in_shape = module.weight.shape
        assert rank < min(out_dim, prod(in_shape))

        self.weight_a = Parameter(module.weight.new_empty((out_dim, rank)).normal_())
        self.weight_b = Parameter(module.weight.new_zeros((rank, *in_shape)))
        self.bias = Parameter(module.bias.detach().clone()) if exists(module.bias) else None

        if isinstance(module, Linear):
            self.fn = F.linear
        else:
            conv_fn = next(fn for cls, fn in CONV_FNS.items() if isinstance(module, cls))
            self.fn = partial(
                conv_fn,
                stride = module.stride,
                padding = module.padding,
                dilation = module.dilation,
                groups = module.groups
            )

    def forward(
        self,
        x # (... d_in) | (... c_in ...)
    ):
        weight = einsum(self.weight_a, self.weight_b, 'o r, r ... -> o ...')
        return self.fn(x, weight, self.bias)

class TTTModule(Module):
    def __init__(
        self,
        module,
        out_dim,
        *,
        channels_first = False,
        lr = 1e-1,
        wd = 0.01,
        decay_to_init = True,
        learn_lr_wd = True,
        grad_clip = 1.0,
        use_muon = False,
        muon_steps = 5,
        muon_lr = 5e-2
    ):
        super().__init__()
        self.module = module
        self.out_dim = out_dim
        self.channels_first = channels_first
        self.lr = lr
        self.wd = wd
        self.decay_to_init = decay_to_init
        self.grad_clip = grad_clip
        self.use_muon = use_muon
        self.muon_steps = muon_steps
        self.muon_lr = muon_lr

        params = list(module.parameters())
        self.log_lr_wd = Parameter(params[0].new_zeros((2, len(params)))) if learn_lr_wd else None

        self.record_out = False
        self.last_out = None
        self.batch_params = None
        self.init_batch_params = None

    def init_memory(self, batch):
        params = tree_map(
            lambda t: repeat(t, '... -> b ...', b = batch),
            dict(self.module.named_parameters())
        )
        self.batch_params = params
        self.init_batch_params = params
        self.last_out = None

    def detach_memory(self):
        if not exists(self.batch_params):
            return

        self.batch_params = tree_map(
            lambda t: t.detach().requires_grad_(t.requires_grad),
            self.batch_params
        )

    def reset(self):
        self.batch_params = None
        self.init_batch_params = None
        self.last_out = None

    def update(
        self,
        grads,               # dict[str, (b ...) | None]
        *,
        lr_gate = None,      # (b) | None
        wd_gate = None,      # (b) | None
        create_graph = False
    ):
        learned_lr, learned_wd = (
            self.log_lr_wd.clamp(-4., 4.).exp()
            if exists(self.log_lr_wd) else (None, None)
        )

        new_params = dict()

        for i, (name, param) in enumerate(self.batch_params.items()):
            grad = grads[name]

            if not exists(grad):
                new_params[name] = param if create_graph else param.detach().requires_grad_()
                continue

            if exists(self.grad_clip):
                grad = clip_grad_norm(grad, self.grad_clip)

            grad, is_muon = newtonschulz5(grad, steps = self.muon_steps) if self.use_muon else (grad, False)

            lr = self.muon_lr if is_muon else self.lr
            wd = self.wd

            if exists(learned_lr):
                lr = lr * learned_lr[i]
                wd = wd * learned_wd[i]

            if exists(lr_gate):
                lr = lr * pad_right_ndim_to(lr_gate, param.ndim)
                wd = wd * pad_right_ndim_to(wd_gate, param.ndim)

            # prior-anchored decay pulls fast weights back toward init

            decay = (param - self.init_batch_params[name]) if self.decay_to_init else param
            param = param - lr * grad - lr * wd * decay

            new_params[name] = param if create_graph else param.detach().requires_grad_()

        self.batch_params = new_params

    def forward(
        self,
        x # (b ... d_in) | (b c_in ...)
    ):
        if not exists(self.batch_params):
            return self.module(x)

        # unfold folded batch dims (b * k, ...) before per-sample vmap

        b = first_tensor(self.batch_params).shape[0]
        folded = x.shape[0] != b

        if folded:
            assert divisible_by(x.shape[0], b)
            x = rearrange(x, '(b k) ... -> b k ...', b = b)

        out = vmap(partial(functional_call, self.module))(self.batch_params, x)

        if self.record_out:
            self.last_out = (
                rearrange(out, 'b k c ... -> b (k ...) c' if folded else 'b c ... -> b (...) c')
                if self.channels_first else out
            )

        if folded:
            out = rearrange(out, 'b k ... -> (b k) ...')

        return out

# inner loss & data gate

class TTTLatentLoss(Module):
    def __init__(
        self,
        dim,
        hidden_dim = None,
        num_layers = 2
    ):
        super().__init__()
        hidden_dim = default(hidden_dim, dim)
        dims = (dim, *((hidden_dim,) * (num_layers - 1)), dim)

        layers = [RMSNorm(dim)]
        for i, (dim_in, dim_out) in enumerate(zip(dims[:-1], dims[1:])):
            is_last = i == (num_layers - 1)
            layers.append(Linear(dim_in, dim_out))

            if is_last:
                continue

            layers.append(GELU())

        self.predictor = Sequential(*layers)

    def forward(
        self,
        h # (b ... d)
    ):
        if h.ndim > 3 and h.shape[1] == 1:
            h = rearrange(h, 'b ... d -> b (...) d')

        # next-step latent prediction with stop-gradient targets

        can_shift = h.ndim >= 3 and h.shape[1] > 1
        target = h.roll(-1, dims = 1) if can_shift else h

        loss = F.smooth_l1_loss(self.predictor(h), target.detach(), reduction = 'none') # (b ... d)
        return reduce(loss, 'b ... -> b', 'mean')                                       # (b)

class TTTDataGate(Module):
    def __init__(
        self,
        dim,
        num_targets
    ):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.proj = Linear(dim + 1, num_targets * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        h,              # (b ... d)
        loss_per_batch  # (b)
    ):
        h = reduce(self.norm(h), 'b ... d -> b d', 'mean')  # (b d)

        # gate lr and wd in (0, 2) from pooled latents and inner loss

        feat, _ = pack((h, loss_per_batch.detach()), 'b *') # (b (d + 1))
        gates = 2. * self.proj(feat).sigmoid()              # (b (2 m))
        return gates.chunk(2, dim = -1)                     # (b m), (b m)

# module discovery

def cast_items(items):
    return (items,) if isinstance(items, (str, Module, Parameter)) else tuple(items)

def collect_targets(net, items):
    items = cast_items(items)

    named_mods = tuple((name, mod) for name, mod in net.named_modules() if name)
    named_params = tuple(
        (f'{name}.{p_name}', p, mod)
        for name, mod in named_mods
        for p_name, p in mod.named_parameters(recurse = False)
    )
    param_id_owner = {id(p): mod for _, p, mod in named_params}

    # resolve module objects, parameters, or fnmatch patterns

    matched = []

    for item in items:
        if isinstance(item, Module):
            matched.append(item)
            continue

        if isinstance(item, Parameter):
            matched.append(param_id_owner[id(item)])
            continue

        mods = [mod for name, mod in named_mods if fnmatch(name, item)]
        mods = mods or [mod for name, _, mod in named_params if fnmatch(name, item)]
        assert len(mods) > 0, f'no module or parameter matched {item!r}'
        matched.extend(mods)

    # expand matched containers to deduplicated fast-weight layers

    return list(dict.fromkeys(
        m for mod in matched for m in mod.modules() if isinstance(m, FAST_WEIGHT_TYPES)
    ))

def attach_ttt_modules(net, ttt_modules, ttt_low_rank_modules, **ttt_kwargs):
    low_rank_map = {
        id(mod): rank
        for target, rank in ttt_low_rank_modules
        for mod in collect_targets(net, (target,))
    }

    low_rank_targets = [target for target, _ in ttt_low_rank_modules]
    unique_targets = collect_targets(net, (*cast_items(ttt_modules), *low_rank_targets))

    parents = {
        id(child): (parent, name)
        for parent in net.modules()
        for name, child in parent.named_children()
    }

    # swap each target layer in-place with a fast-weight wrapper

    wrappers = []

    for mod in unique_targets:
        parent, name = parents[id(mod)]
        rank = low_rank_map.get(id(mod))
        inner = LowRankModule(mod, rank) if exists(rank) else mod

        wrapper = TTTModule(
            inner,
            out_dim = mod.weight.shape[0],
            channels_first = isinstance(mod, CONV_TYPES),
            **ttt_kwargs
        )
        parent.register_module(name, wrapper)
        wrappers.append(wrapper)

    return wrappers

# ttt wrapper

class TTTWrapper(Module):
    def __init__(
        self,
        net: Module,
        *,
        ttt_modules = (),
        ttt_low_rank_modules = (),
        ttt_lr = 1e-1,
        ttt_wd = 0.01,
        ttt_decay_to_init = True,
        ttt_learn_lr_wd = True,
        ttt_data_gated_lr_wd = True,
        ttt_grad_clip: float | None = 1.0,
        ttt_use_muon = False,
        ttt_muon_steps = 5,
        ttt_muon_lr = 5e-2,
        inner_loss_fn = None,
        seq_dim: int = 1,
        chunk_size: int | None = None,
        chunk_overlap: int = 0,
        pin_first_frame: bool = False,
        tbptt_steps: int | None = None
    ):
        super().__init__()
        if exists(chunk_size):
            assert chunk_size > chunk_overlap >= 0

        self.net = net
        self.seq_dim = seq_dim
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.pin_first_frame = pin_first_frame
        self.tbptt_steps = tbptt_steps

        self.ttt_wrappers = attach_ttt_modules(
            net,
            ttt_modules,
            ttt_low_rank_modules,
            lr = ttt_lr,
            wd = ttt_wd,
            decay_to_init = ttt_decay_to_init,
            learn_lr_wd = ttt_learn_lr_wd,
            grad_clip = ttt_grad_clip,
            use_muon = ttt_use_muon,
            muon_steps = ttt_muon_steps,
            muon_lr = ttt_muon_lr
        )

        self.inner_loss_fn = inner_loss_fn
        self.ttt_latent_loss = None
        self.ttt_gate = None
        self._pinned_frame = None
        self._prev_out = None

        if not self.has_ttt:
            return

        # tap the last fast-weight layer for latent loss and data gating

        last_wrapper = self.ttt_wrappers[-1]
        last_wrapper.record_out = True
        tap_dim = last_wrapper.out_dim
        tap_param = next(last_wrapper.module.parameters())

        if not exists(inner_loss_fn):
            self.ttt_latent_loss = TTTLatentLoss(tap_dim).to(tap_param)

        if ttt_data_gated_lr_wd:
            self.ttt_gate = TTTDataGate(tap_dim, num_targets = len(self.ttt_wrappers)).to(tap_param)

    @property
    def has_ttt(self):
        return len(self.ttt_wrappers) > 0

    def reset(self):
        for w in self.ttt_wrappers:
            w.reset()
        self._pinned_frame = None
        self._prev_out = None

    def init_memory(self, batch):
        for w in self.ttt_wrappers:
            w.init_memory(batch)
        self._pinned_frame = None
        self._prev_out = None

    def detach_memory(self):
        for w in self.ttt_wrappers:
            w.detach_memory()

    def _pin_frame(
        self,
        chunk # (b ...)
    ):
        if not (self.pin_first_frame and exists(self.chunk_size)):
            return chunk, False

        # cache frame 0 on first chunk and prepend to anchor later chunks

        if not exists(self._pinned_frame):
            self._pinned_frame = chunk.narrow(self.seq_dim, 0, 1).detach()
            return chunk, False

        return cat((self._pinned_frame, chunk), dim = self.seq_dim), True

    def _compute_inner_loss(
        self,
        out,
        chunk, # (b ...)
        h      # (b ... d)
    ):
        if not exists(self.inner_loss_fn):
            return self.ttt_latent_loss(h) # (b)

        loss_t = self.inner_loss_fn(out, chunk, self._prev_out)
        return reduce(loss_t, 'b ... -> b', 'mean') if exists(loss_t) else None # (b) | None

    def update_ttt(
        self,
        out,
        chunk,               # (b ...)
        create_graph = False
    ):
        if not self.has_ttt:
            return

        h = self.ttt_wrappers[-1].last_out                        # (b ... d)
        loss_per_batch = self._compute_inner_loss(out, chunk, h)  # (b) | None

        if not exists(loss_per_batch):
            return

        # data-gated lr and weight decay per fast-weight module

        if exists(self.ttt_gate):
            lr_gates, wd_gates = self.ttt_gate(h, loss_per_batch) # (b m), (b m)
            lr_gates = lr_gates.unbind(dim = -1)
            wd_gates = wd_gates.unbind(dim = -1)
        else:
            lr_gates = wd_gates = (None,) * len(self.ttt_wrappers)

        # inner-loop gradients wrt per-batch fast weights

        param_trees = [w.batch_params for w in self.ttt_wrappers]
        flat_params, spec = tree_flatten(param_trees)

        flat_grads = torch.autograd.grad(
            loss_per_batch.sum(),
            flat_params,
            create_graph = create_graph,
            retain_graph = create_graph,
            allow_unused = True
        )

        grad_trees = tree_unflatten(flat_grads, spec)

        for w, w_grads, lr_gate, wd_gate in zip(self.ttt_wrappers, grad_trees, lr_gates, wd_gates):
            w.update(w_grads, lr_gate = lr_gate, wd_gate = wd_gate, create_graph = create_graph)

    def step(
        self,
        chunk,               # (b ...)
        *,
        update = True,
        create_graph = None,
        **kwargs
    ):
        create_graph = default(create_graph, self.training)
        forward_context = torch.enable_grad if self.has_ttt else nullcontext

        # math sdpa required for double backward through attention

        sdpa_context = partial(sdpa_kernel, SDPBackend.MATH) if (self.has_ttt and create_graph) else nullcontext

        with forward_context(), sdpa_context():
            if self.has_ttt and not exists(self.ttt_wrappers[0].batch_params):
                self.init_memory(chunk.shape[0])

            model_in, did_pin = self._pin_frame(chunk)
            raw_out = self.net(model_in, **kwargs)

            per_frame = did_pin and is_per_frame_output(raw_out, model_in.shape[self.seq_dim])
            out = slice_seq(raw_out, 1) if per_frame else raw_out

            # test-time update on current chunk

            if update and self.has_ttt:
                self.update_ttt(out, chunk, create_graph = create_graph)

            self._prev_out = detach_tree(out)

        return out

    def forward(
        self,
        x,                   # (b ... t ...)
        *,
        update_last = False,
        **kwargs
    ):
        forward_context = torch.enable_grad if self.has_ttt else nullcontext

        with forward_context():
            self.init_memory(x.shape[0])

            outputs = []
            per_frame = None

            # stream chunks sequentially, carrying fast weights across chunks

            for idx, (chunk, overlap, is_last) in enumerate(iter_chunks(x, self.seq_dim, self.chunk_size, self.chunk_overlap)):
                out = self.step(chunk, update = update_last or not is_last, create_graph = self.training, **kwargs)

                if not exists(per_frame):
                    per_frame = exists(self.chunk_size) and is_per_frame_output(out, chunk.shape[self.seq_dim])

                outputs.append(slice_seq(out, overlap) if per_frame else out)

                # truncated bptt across fast-weight updates

                if not is_last and exists(self.tbptt_steps) and divisible_by(idx + 1, self.tbptt_steps):
                    self.detach_memory()

            return combine_seq(outputs, cat if per_frame else stack)


if __name__ == '__main__':
    from vit_pytorch.vggt import VGGT

    vggt = VGGT(
        patch_size = 14,
        dim = 256,
        depth = 6,
        heads = 8,
        dim_head = 32,
        enable_track = False
    )

    # penultimate feedforwards (layers 3 and 4) with fast weights

    model = TTTWrapper(
        vggt,
        ttt_modules = 'aggregator.layers.[34].1.3',
        chunk_size = 4,
        chunk_overlap = 1,
        pin_first_frame = True
    )

    video = torch.randn(2, 10, 3, 56, 56)

    out = model(video)

    assert out.pose_enc.shape == (2, 10, 9)
    assert out.depth.shape == (2, 10, 56, 56, 1)
    assert out.world_points.shape == (2, 10, 56, 56, 3)

    loss = out.pose_enc.pow(2).mean() + out.world_points.pow(2).mean()
    loss.backward()
