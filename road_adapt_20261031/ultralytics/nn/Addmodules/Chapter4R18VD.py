"""Opt-in Chapter 4 ResNet18-vd backbone; legacy variant-b modules stay unchanged.

Architecture adapted from lyuwenyu/RT-DETR (Apache-2.0), immutable upstream
commit df2a96c8c3a098567a1149bf0248da6efe6d495d, presnet.py/common.py.
Only the backbone is reproduced, with trainable BN (freeze_norm=False).
"""
from collections import OrderedDict

import torch.nn as nn
import torch.nn.functional as F

from .WeatherHFC import HaarDownsample

__all__ = ('R18VDConvNormLayer', 'R18VDBasicBlock', 'R18VDStage', 'R18VDHaarStage')


class R18VDConvNormLayer(nn.Module):
    """Author's bias-free convolution and trainable BatchNorm defaults."""
    def __init__(self, ch_in, ch_out, filter_size, stride, groups=1, act=None):
        super().__init__()
        self.conv = nn.Conv2d(ch_in, ch_out, filter_size, stride,
                              padding=(filter_size - 1) // 2, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(ch_out, eps=1e-5, momentum=.1)
        self.act = nn.Identity() if act is None else nn.ReLU(inplace=True)
        if act not in (None, 'relu'):
            raise ValueError('The R18-vd profile uses author ReLU activation')

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class R18VDBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, ch_in, ch_out, stride, shortcut):
        super().__init__()
        self.shortcut = shortcut
        if not shortcut:
            if stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', R18VDConvNormLayer(ch_in, ch_out, 1, 1)),
                ]))
            else:
                self.short = R18VDConvNormLayer(ch_in, ch_out, 1, stride)
        self.branch2a = R18VDConvNormLayer(ch_in, ch_out, 3, stride, act='relu')
        self.branch2b = R18VDConvNormLayer(ch_out, ch_out, 3, 1)

    def forward(self, x):
        short = x if self.shortcut else self.short(x)
        return F.relu(self.branch2b(self.branch2a(x)) + short, inplace=True)


class R18VDStage(nn.Module):
    """Explicit model.4..7 stage topology matching author PResNet18-vd."""
    def __init__(self, ch_in, ch_out, count, block='BasicBlock', stage_num=2, att=False):
        super().__init__()
        if block != 'BasicBlock' or att or stage_num not in (2, 3, 4, 5) or count != 2:
            raise ValueError('R18-vd requires two BasicBlocks per stage, without attention')
        self.blocks = nn.ModuleList([
            R18VDBasicBlock(ch_in, ch_out, 1 if stage_num == 2 else 2, False),
            R18VDBasicBlock(ch_out, ch_out, 1, True),
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class _R18VDHaarBlock(nn.Module):
    """One shared Haar tensor feeds both new P2->P3 residual projections."""
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.haar = HaarDownsample()
        self.branch2a = R18VDConvNormLayer(4 * ch_in, ch_out, 1, 1, act='relu')
        self.branch2b = R18VDConvNormLayer(ch_out, ch_out, 3, 1)
        self.short = R18VDConvNormLayer(4 * ch_in, ch_out, 1, 1)

    def forward(self, x):
        transformed = self.haar(x)
        return F.relu(self.branch2b(self.branch2a(transformed)) + self.short(transformed), inplace=True)


class R18VDHaarStage(R18VDStage):
    def __init__(self, ch_in, ch_out, count, block='BasicBlock', stage_num=3, att=False):
        super().__init__(ch_in, ch_out, count, block, stage_num, att)
        if stage_num != 3:
            raise ValueError('The Haar factor changes only P2->P3 (stage 3)')
        self.blocks[0] = _R18VDHaarBlock(ch_in, ch_out)
