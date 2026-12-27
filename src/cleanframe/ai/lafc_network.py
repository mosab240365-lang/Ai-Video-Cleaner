"""Inference-only definition of LAFC, the flow-completion network that accompanies FGT.

Adapted from https://github.com/hitachinsk/FGT (ECCV 2022),
Copyright (c) 2022 Kaidong Zhang, MIT License (see THIRD_PARTY_NOTICES.md).
Parameter names match the published ``lafc.pth.tar`` checkpoint.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_FLOWS, FLOW_INTERVAL, FEATS = 3, 3, 48


class Conv(nn.Module):
    def __init__(self, conv, c_in, c_out, kernel_size, stride=1, padding=0, dilation=1,
                 activation=True):
        super().__init__()
        self.featureConv = conv(c_in, c_out, kernel_size, stride, padding, dilation)
        self.activation = nn.LeakyReLU(0.2) if activation else nn.Identity()

    def forward(self, x):
        return self.activation(self.featureConv(x))


def conv2d(*args, **kwargs):
    return Conv(nn.Conv2d, *args, **kwargs)


def conv3d(*args, **kwargs):
    return Conv(nn.Conv3d, *args, **kwargs)


class Deconv2d(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = conv2d(c_in, c_out, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2))


class P3DBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, stride, padding, residual):
        super().__init__()
        self.conv1 = conv3d(c_in, c_out, (1, kernel_size, kernel_size), (1, stride, stride),
                            (0, padding, padding))
        self.conv2 = conv3d(c_out, c_out, (3, 1, 1), 1, (1, 0, 0))
        self.residual = residual

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        return x + out if self.residual else out


class LAFC(nn.Module):
    """flows [1,2,3,H,W] (holes pre-filled), masks [1,1,3,H,W] -> completed middle flow."""

    def __init__(self):
        super().__init__()
        n = FEATS
        self.encoder2 = nn.Sequential(
            nn.ReplicationPad3d((2, 2, 2, 2, 0, 0)),
            P3DBlock(3, n, 5, 1, 0, False),
            P3DBlock(n, n * 2, 3, 2, 1, False),
        )
        self.encoder4 = nn.Sequential(
            P3DBlock(n * 2, n * 2, 3, 1, 1, True),
            P3DBlock(n * 2, n * 4, 3, 2, 1, False),
        )
        self.res_blocks = nn.Sequential(P3DBlock(n * 4, n * 4, 3, 1, 1, True))
        condense = (NUM_FLOWS, 1, 1)
        self.condense2 = conv3d(n * 2, n * 2, condense)
        self.condense4_pre = conv3d(n * 4, n * 4, condense)
        self.condense4_post = conv3d(n * 4, n * 4, condense)
        self.middle = nn.Sequential(
            *[conv2d(n * 4, n * 4, 3, padding=d, dilation=d) for d in (8, 4, 2, 1)])
        self.decoder2 = nn.Sequential(
            Deconv2d(n * 8, n * 2), conv2d(n * 2, n * 2, 3, padding=1),
            conv2d(n * 2, n * 2, 3, padding=1))
        self.decoder = nn.Sequential(
            Deconv2d(n * 4, n), conv2d(n, n // 2, 3, padding=1),
            conv2d(n // 2, 2, 3, padding=1, activation=False))

    def forward(self, flows, masks):
        e2 = self.encoder2(torch.cat((flows, masks), dim=1))
        c_e2 = self.condense2(e2).squeeze(2)
        e4 = self.encoder4(e2)
        c_e4_pre = self.condense4_pre(e4).squeeze(2)
        filled = self.middle(self.condense4_post(self.res_blocks(e4)).squeeze(2))
        up = self.decoder2(torch.cat((filled, c_e4_pre), dim=1))
        return self.decoder(torch.cat((up, c_e2), dim=1))
