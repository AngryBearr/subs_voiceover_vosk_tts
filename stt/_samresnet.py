# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2021 Shuai Wang (wsstriving@gmail.com)
# Copyright (c) 2024 XiaoyiQin, Yuke Lin (linyuke0609@gmail.com), Shuai Wang (wsstriving@gmail.com)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications for subs_voiceover_vosk_tts (2026):
# - Combined WeSpeaker's SimAMBasicBlock, ResNet, SimAM_ResNet100_ASP (wespeaker/models/samresnet.py)
#   and ASP pooling (wespeaker/models/pooling_layers.py) into one self-contained inference module.
# - Added PEP 484 type annotations and removed unused SimAM_ResNet34 / 3D-input pooling branches.
"""Self-contained WeSpeaker SimAM-ResNet100-ASP backbone (Apache-2.0)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ASP(nn.Module):
    """Attentive Statistics Pooling over ``(B, C, F, T)`` ResNet feature maps."""

    def __init__(self, in_planes: int, acoustic_dim: int = 80, hidden_dim: int = 128) -> None:
        super().__init__()
        outmap_size = acoustic_dim // 8
        self.feature_dim = in_planes * 8 * outmap_size
        self.out_dim = self.feature_dim * 2
        self.attention = nn.Sequential(
            nn.Conv1d(self.feature_dim, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, self.feature_dim, kernel_size=1),
            nn.Softmax(dim=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.size(0), -1, x.size(-1))
        w = self.attention(x)
        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-5))
        return torch.cat([mu, sg], dim=1)


class SimAMBasicBlock(nn.Module):
    """ResNet basic block with parameter-free SimAM 3D attention."""

    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        self.downsample: nn.Module = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def _simam(self, x: torch.Tensor, lambda_p: float = 1e-4) -> torch.Tensor:
        n = x.shape[2] * x.shape[3] - 1
        d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        v = d.sum(dim=[2, 3], keepdim=True) / n
        e_inv = d / (4.0 * (v + lambda_p)) + 0.5
        return x * self.sigmoid(e_inv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self._simam(out)
        out = out + self.downsample(x)
        return self.relu(out)


class _SimAMResNet(nn.Module):
    def __init__(self, in_planes: int, num_blocks: tuple[int, int, int, int], in_ch: int = 1) -> None:
        super().__init__()
        self.in_planes = in_planes
        self.conv1 = nn.Conv2d(in_ch, in_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(in_planes, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(in_planes * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(in_planes * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(in_planes * 8, num_blocks[3], stride=2)

    def _make_layer(self, planes: int, count: int, stride: int) -> nn.Sequential:
        layers = []
        for step in (stride, *(1,) * (count - 1)):
            layers.append(SimAMBasicBlock(self.in_planes, planes, stride=step))
            self.in_planes = planes * SimAMBasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)


class SimAMResNet100ASP(nn.Module):
    """WeSpeaker ``SimAM_ResNet100_ASP``: 80-bin fbank ``(B, T, 80)`` -> ``(B, embed_dim)``."""

    def __init__(self, in_planes: int = 64, embed_dim: int = 256, acoustic_dim: int = 80, dropout: float = 0.0) -> None:
        super().__init__()
        self.front = _SimAMResNet(in_planes, (6, 16, 24, 3))
        self.pooling = ASP(in_planes, acoustic_dim)
        self.bottleneck = nn.Linear(self.pooling.out_dim, embed_dim)
        self.drop = nn.Dropout(dropout) if dropout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.front(x.unsqueeze(dim=1))
        x = self.pooling(x)
        if self.drop is not None:
            x = self.drop(x)
        return self.bottleneck(x)
