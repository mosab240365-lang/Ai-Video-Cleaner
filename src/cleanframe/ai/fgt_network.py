"""Inference-only definition of FGT, the Flow-Guided Transformer for Video Inpainting.

Adapted from https://github.com/hitachinsk/FGT (ECCV 2022),
Copyright (c) 2022 Kaidong Zhang, MIT License (see THIRD_PARTY_NOTICES.md).

Parameter names match the published ``fgt.pth.tar`` checkpoint exactly. Changes
from the original: training-only code removed, the duplicated "native" and
"arbitrary size" branches merged into one, explicit softmax attention replaced
by ``scaled_dot_product_attention``, and every layer that treats frames
independently runs one frame at a time. The results are the same; peak memory
is several times lower, which is what makes 4 GB graphics cards usable.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def per_frame(fn, *tensors):
    """Apply ``fn`` to one frame at a time along the batch dimension."""
    return torch.cat([fn(*(x[i:i + 1] for x in tensors)) for i in range(tensors[0].shape[0])])


KERNEL, STRIDE, PADDING = (7, 7), (3, 3), (3, 3)
HIDDEN, FLOW_HIDDEN, CNUM, HEADS = 512, 256, 64, 4
TEMPORAL_GROUPS, WINDOW, GLOBAL_DOWNSAMPLE, MLP_RATIO, NUM_BLOCKS = 2, 8, 4, 40, 8


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, stride=1, padding=0, activation=True):
        super().__init__()
        self.featureConv = nn.Conv2d(c_in, c_out, kernel_size, stride, padding)
        self.activation = nn.LeakyReLU(0.2) if activation else nn.Identity()

    def forward(self, x):
        return self.activation(self.featureConv(x))


class DeconvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = ConvBlock(c_in, c_out, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2))


class Encoder(nn.Module):
    GROUPS = (1, 2, 4, 8, 1)

    def __init__(self, in_channels):
        super().__init__()
        spec = [
            (in_channels, 64, 2, 1), (64, 64, 1, 1), (64, 128, 2, 1), (128, 256, 1, 1),
            (256, 384, 1, 1), (640, 512, 1, 2), (768, 384, 1, 4), (640, 256, 1, 8),
            (512, 128, 1, 1),
        ]
        layers = []
        for c_in, c_out, stride, groups in spec:
            layers += [nn.Conv2d(c_in, c_out, 3, stride, 1, groups=groups), nn.LeakyReLU(0.2)]
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        n, _, h, w = x.shape
        h, w = h // 4, w // 4
        out, skip = x, None
        for i, layer in enumerate(self.layers):
            if i == 8:
                skip = out
            if i > 8 and i % 2 == 0:
                g = self.GROUPS[(i - 8) // 2]
                out = torch.cat([skip.view(n, g, -1, h, w), out.view(n, g, -1, h, w)], 2)
                out = out.view(n, -1, h, w)
            out = layer(out)
        return out


class AddPosEmb(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)

    def forward(self, x, h, w):
        n, _, c = x.shape
        feat = x.transpose(1, 2).view(n, c, h, w)
        return (self.proj(feat) + feat).flatten(2).transpose(1, 2)


class Vec2Patch(nn.Module):
    def __init__(self, channel, hidden):
        super().__init__()
        self.embedding = nn.Linear(hidden, KERNEL[0] * KERNEL[1] * channel)

    def forward(self, x, output_size):
        return F.fold(self.embedding(x).permute(0, 2, 1), output_size, KERNEL,
                      stride=STRIDE, padding=PADDING)


class FusionFeedForward(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.kernel_area = KERNEL[0] * KERNEL[1]
        inner = self.kernel_area * MLP_RATIO
        self.conv1 = nn.Linear(hidden, inner)
        # indices 1 and 3 are placeholders for dropout so that keys match the checkpoint
        self.conv2 = nn.Sequential(nn.ReLU(), nn.Identity(), nn.Linear(inner, hidden),
                                   nn.Identity())

    def forward(self, x, output_size):
        # One frame at a time: this expansion is the largest activation of the network.
        ones = x.new_ones(1, self.kernel_area, x.shape[1])
        norm = F.fold(ones, output_size, KERNEL, stride=STRIDE, padding=PADDING)
        out = torch.empty_like(x)
        for i in range(x.shape[0]):
            y = self.conv1(x[i:i + 1]).permute(0, 2, 1)
            y = F.fold(y, output_size, KERNEL, stride=STRIDE, padding=PADDING) / norm
            y = F.unfold(y, KERNEL, stride=STRIDE, padding=PADDING).permute(0, 2, 1)
            out[i:i + 1] = self.conv2(y)
        return out


def attention(q, k, v):
    """Attention over (..., heads, tokens, channels).

    PyTorch's memory-efficient kernels only accept four dimensions. With five it silently
    builds the full token-by-token matrix, which takes gigabytes, so groups join the batch.
    """
    out = F.scaled_dot_product_attention(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1))
    return out.view(q.shape[:-1] + v.shape[-1:])


class TemporalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query_embedding = nn.Linear(dim, dim)
        self.key_embedding = nn.Linear(dim, dim)
        self.value_embedding = nn.Linear(dim, dim)
        self.output_linear = nn.Linear(dim, dim)

    def forward(self, x, t, h, w):
        g = TEMPORAL_GROUPS
        bt, n, c = x.shape
        b, c_h = bt // t, c // HEADS
        wh, ww = math.ceil(h / g), math.ceil(w / g)
        pad_r, pad_b = (ww - w % ww) % ww, (wh - h % wh) % wh
        new_h, new_w = h + pad_b, w + pad_r
        win_h, win_w = new_h // g, new_w // g
        x = F.pad(x.view(bt, h, w, c), (0, 0, 0, pad_r, 0, pad_b))

        def split(y):
            y = y.view(b, t, g, win_h, g, win_w, HEADS, c_h)
            return y.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, g * g, HEADS, -1, c_h)

        q, k = split(self.query_embedding(x)), split(self.key_embedding(x))
        v = split(self.value_embedding(x))
        att = attention(q, k, v)
        att = att.view(b, g, g, HEADS, t, win_h, win_w, c_h)
        att = att.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(bt, new_h, new_w, c)
        return self.output_linear(att[:, :h, :w].reshape(bt, n, c))


class SpatialAttention(nn.Module):
    """Windowed attention with global tokens, queries and keys guided by optical flow."""

    def __init__(self, dim, flow_dim):
        super().__init__()
        both = dim + flow_dim
        self.query_embedding = nn.Linear(both, dim)
        self.key_embedding = nn.Linear(both, dim)
        self.value_embedding = nn.Linear(dim, dim)
        self.output_linear = nn.Linear(dim, dim)
        k = GLOBAL_DOWNSAMPLE
        self.global_extract_v = nn.Conv2d(dim, dim, k, k, groups=dim)
        self.global_extract_k = nn.Conv2d(both, both, k, k, groups=both)
        self.q_norm = nn.LayerNorm(both)
        self.k_norm = nn.LayerNorm(both)
        self.v_norm = nn.LayerNorm(dim)
        self.reweightFlow = nn.Sequential(nn.Linear(both, flow_dim), nn.Sigmoid())

    def forward(self, x, f, h, w):
        ws = WINDOW
        bt, n, c = x.shape
        pad_r, pad_b = (ws - w % ws) % ws, (ws - h % ws) % ws
        new_h, new_w = h + pad_b, w + pad_r
        gh, gw = new_h // ws, new_w // ws
        x = F.pad(x.view(bt, h, w, c), (0, 0, 0, pad_r, 0, pad_b))
        f = F.pad(f.view(bt, h, w, -1), (0, 0, 0, pad_r, 0, pad_b))
        f = f * self.reweightFlow(torch.cat((x, f), dim=-1))
        qk = torch.cat((x, f), dim=-1)

        def windows(y):
            y = y.reshape(bt, gh, ws, gw, ws, y.shape[-1]).transpose(2, 3)
            return y.reshape(bt, gh * gw, ws * ws, y.shape[-1])

        def global_tokens(conv, y):
            y = conv(y.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
            return y.unsqueeze(1).expand(-1, gh * gw, -1, -1)

        def heads(y):
            return y.reshape(bt, gh * gw, -1, HEADS, c // HEADS).transpose(2, 3)

        q = windows(qk)
        k = torch.cat((q, global_tokens(self.global_extract_k, qk)), dim=2)
        v = torch.cat((windows(x), global_tokens(self.global_extract_v, x)), dim=2)
        att = attention(
            heads(self.query_embedding(self.q_norm(q))),
            heads(self.key_embedding(self.k_norm(k))),
            heads(self.value_embedding(self.v_norm(v))),
        )
        x = att.transpose(2, 3).reshape(bt, gh, gw, ws, ws, c)
        x = x.transpose(2, 3).reshape(bt, new_h, new_w, c)[:, :h, :w]
        return self.output_linear(x.reshape(bt, n, c))


class TemporalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = TemporalAttention(HIDDEN)
        self.ffn = FusionFeedForward(HIDDEN)
        self.norm1 = nn.LayerNorm(HIDDEN)
        self.norm2 = nn.LayerNorm(HIDDEN)

    def forward(self, x, t, h, w, size):
        x = x + self.attention(self.norm1(x), t, h, w)
        return x + self.ffn(self.norm2(x), size)


class SpatialTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = SpatialAttention(HIDDEN, FLOW_HIDDEN)
        self.ffn = FusionFeedForward(HIDDEN)
        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, x, f, h, w, size):
        x = x + per_frame(lambda a, b: self.attention(a, b, h, w), x, f)
        return x + self.ffn(self.norm(x), size)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.t_transformer = TemporalTransformer()
        self.s_transformer = SpatialTransformer()

    def forward(self, x, f, t, h, w, size):
        return self.s_transformer(self.t_transformer(x, t, h, w, size), f, h, w, size)


class Decoder(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.layer1 = DeconvBlock(c_in, c_in)
        self.layer2 = ConvBlock(c_in, c_in // 2, 3, padding=1)
        self.layer3 = DeconvBlock(c_in // 2, c_in // 2)
        self.final = ConvBlock(c_in // 2, c_out, 3, padding=1, activation=False)

    def forward(self, x):
        return self.final(self.layer3(self.layer2(self.layer1(x))))


class FGT(nn.Module):
    """frames [1,T,3,H,W] in [-1,1] with holes zeroed, flows [1,T,2,H,W], masks [1,T,1,H,W]."""

    def __init__(self):
        super().__init__()
        self.frame_endoder = Encoder(4)  # (sic) spelling comes from the checkpoint
        self.flow_encoder = nn.Sequential(
            nn.ReplicationPad2d(2),
            ConvBlock(2, CNUM, 5),
            ConvBlock(CNUM, CNUM * 2, 3, 2, 1),
            ConvBlock(CNUM * 2, CNUM * 2, 3, 1, 1),
            ConvBlock(CNUM * 2, CNUM * 2, 3, 2, 1),
        )
        self.patch2vec = nn.Conv2d(CNUM * 2, HIDDEN, KERNEL, STRIDE, PADDING)
        self.f_patch2vec = nn.Conv2d(CNUM * 2, FLOW_HIDDEN, KERNEL, STRIDE, PADDING)
        self.add_pos_emb = AddPosEmb(HIDDEN)
        self.first_t_transformer = TemporalTransformer()
        self.first_s_transformer = SpatialTransformer()
        self.transformer = nn.Sequential(*[TransformerBlock() for _ in range(NUM_BLOCKS // 2 - 1)])
        self.vec2patch = Vec2Patch(CNUM * 2, HIDDEN)
        self.decoder = Decoder(CNUM * 2, 3)

    def forward(self, frames, flows, masks):
        _, t, _, height, width = frames.shape
        size = (height // 4, width // 4)
        enc = per_frame(self.frame_endoder, torch.cat((frames, masks), dim=2).flatten(0, 1))
        flow_feat = per_frame(lambda y: self.f_patch2vec(self.flow_encoder(y)),
                              flows.flatten(0, 1))
        x = self.patch2vec(enc)
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        f = flow_feat.flatten(2).transpose(1, 2)
        x = self.first_t_transformer(x, t, h, w, size)
        x = self.add_pos_emb(x, h, w)
        x = self.first_s_transformer(x, f, h, w, size)
        for block in self.transformer:
            x = block(x, f, t, h, w, size)
        return per_frame(lambda e, y: torch.tanh(self.decoder(e + self.vec2patch(y, size))),
                         enc, x)
