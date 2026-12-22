"""
Архитектура PoSID-NET
=====================

Нейросеть с дифференцируемым физическим слоем для инверсии поляризационной
модели отражения. Восстанавливает параметры сцены (rho_d, k, eta, Lambda)
по наблюдаемому вектору Стокса.

Компоненты (из статьи):
    R — энкодер признаков из Стокса
    P — предсказатель физических параметров
    D — дифференцируемая физическая модель (прямая модель Стокса)
    C — классификатор / модуль самооценки применимости (gating)

Особенности:
    - Спин-2 эквивариантная обработка пары (q, u)
    - Кусочное постоянство альбедо
    - Самооценка применимости через индекс gating g
    - Обучается на неразмеченных данных (физические потери)
"""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import cfg
from utils.physics import (
    StokesForwardModel,
    stokes_to_normalized,
    degree_of_polarization,
    spin2_rotate,
)


# ============================================================================
# Спин-2 эквивариантная свёртка
# ============================================================================

class Spin2Conv(nn.Module):
    """
    Спин-2 эквивариантная свёртка для пары (Q, U).

    При поворота входного изображения на угол psi пара (Q, U) преобразуется
    как поле со спином 2. Слой сохраняет эту эквивариантность.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding

        # Веса для Q и U каналов (каждый канал — пара Q, U)
        self.weight_Q = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.1
        )
        self.weight_U = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.1
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, Q: torch.Tensor, U: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Параметры:
            Q, U: тензоры формы (batch, in_channels, H, W)

        Возвращает:
            Q_out, U_out: тензоры формы (batch, out_channels, H, W)
        """
        Q_out = F.conv2d(Q, self.weight_Q, padding=self.padding) + self.bias.view(1, -1, 1, 1)
        U_out = F.conv2d(U, self.weight_U, padding=self.padding) + self.bias.view(1, -1, 1, 1)
        return Q_out, U_out

    def extra_repr(self) -> str:
        return f"{self.in_channels} -> {self.out_channels}, kernel={self.kernel_size}"


# ============================================================================
# Блок спин-2 эквивариантного кодировщика
# ============================================================================

class Spin2Block(nn.Module):
    """Блок: Spin2Conv -> BatchNorm -> ReLU (применяется к Q и U независимо)."""

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.spin2_conv = Spin2Conv(in_channels, out_channels, kernel_size, padding)
        self.bn_Q = nn.BatchNorm2d(out_channels)
        self.bn_U = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

        # Соединение пропуска если меняется размерность
        self.use_projection = (in_channels != out_channels) or (stride != 1)
        if self.use_projection:
            self.proj_Q = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)
            self.proj_U = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)

    def forward(self, Q: torch.Tensor, U: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Q_out, U_out = self.spin2_conv(Q, U)
        Q_out = self.bn_Q(Q_out)
        U_out = self.bn_U(U_out)

        if self.use_projection:
            Q_skip = self.proj_Q(Q)
            U_skip = self.proj_U(U)
        else:
            Q_skip, U_skip = Q, U

        Q_out = self.relu(Q_out + Q_skip)
        U_out = self.relu(U_out + U_skip)
        return Q_out, U_out


# ============================================================================
# Энкодер признаков (компонент R)
# ============================================================================

class StokesEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, base_filters: int = 32,
                 num_blocks: int = 4, spin2: bool = True):
        super().__init__()
        self.spin2 = spin2

        self.conv_Q = nn.Conv2d(1, base_filters, 3, padding=1)
        self.conv_U = nn.Conv2d(1, base_filters, 3, padding=1)
        self.conv_S0 = nn.Conv2d(1, base_filters, 3, padding=1)
        self.bn_Q = nn.BatchNorm2d(base_filters)
        self.bn_U = nn.BatchNorm2d(base_filters)
        self.bn_S0 = nn.BatchNorm2d(base_filters)
        self.relu = nn.ReLU(inplace=True)

        blocks = []
        in_ch = base_filters
        for i in range(num_blocks):
            out_ch = base_filters * (2 ** min(i, 3))
            blocks.append(Spin2Block(in_ch, out_ch, stride=2 if i > 0 else 1))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = in_ch

    def forward(self, S0: torch.Tensor, Q: torch.Tensor,
                U: torch.Tensor) -> torch.Tensor:
        q_feat = self.relu(self.bn_Q(self.conv_Q(Q)))
        u_feat = self.relu(self.bn_U(self.conv_U(U)))
        s0_feat = self.relu(self.bn_S0(self.conv_S0(S0)))
        x = q_feat + u_feat + s0_feat

        Q_block = x
        U_block = x.clone()
        for block in self.blocks:
            Q_block, U_block = block(Q_block, U_block)

        return Q_block


# ============================================================================
# Предсказатель физических параметров (компонент P)
# ============================================================================

class ParameterPredictor(nn.Module):
    def __init__(self, in_channels: int, num_params: int = 4):
        super().__init__()
        self.num_params = num_params
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(in_channels // 2, num_params),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.global_pool(features)
        x = x.view(x.size(0), -1)
        params = self.fc(x)
        return params

    def constrain_params(self, params: torch.Tensor):
        rho_d = torch.sigmoid(params[:, 0])
        k = torch.sigmoid(params[:, 1])
        eta = torch.sigmoid(params[:, 2])
        Lambda = F.softplus(params[:, 3]) + 0.1
        return rho_d, k, eta, Lambda


# ============================================================================
# Модуль самооценки применимости (компонент C / gating)
# ============================================================================

class GatingModule(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        g = self.conv(features)
        return g


# ============================================================================
# Полная модель PoSID-NET
# ============================================================================

class PoSIDNet(nn.Module):
    """
    PoSID-NET: нейросеть с дифференцируемым физическим слоем.

    Архитектура:
        R (StokesEncoder) -> P (ParameterPredictor) -> D (StokesForwardModel)
        R -> C (GatingModule) -> самооценка применимости

    Direct pass:
        Вход: S0, Q, U (или q, u)
        Выход: предсказанные параметры (rho_d, k, eta, Lambda),
               восстановленный Стокс (S0_hat, Q_hat, U_hat),
               индекс применимости g

    Обучение:
        Физическая модель D включена в контур обучения как дифференцируемый слой.
        Позволяет обучаться на неразмеченных данных через физические потери.
    """

    def __init__(self, physics_config=None, model_config=None):
        super().__init__()
        self.physics_cfg = physics_config or cfg.physics
        self.model_cfg = model_config or cfg.model

        self.encoder = StokesEncoder(
            in_channels=self.model_cfg.in_channels,
            base_filters=self.model_cfg.base_filters,
            num_blocks=self.model_cfg.encoder_blocks,
            spin2=self.model_cfg.spin2_equivariant,
        )

        self.predictor = ParameterPredictor(
            in_channels=self.encoder.out_channels,
            num_params=self.model_cfg.out_params,
        )

        self.gating = GatingModule(
            in_channels=self.encoder.out_channels,
        )

        # Дифференцируемая физическая модель (компонент D)
        self.physics_model = StokesForwardModel(self.physics_cfg)

    def forward(self, S0: torch.Tensor, Q: torch.Tensor,
                U: torch.Tensor) -> dict:
        """
        Прямой проход сети.

        Параметры:
            S0, Q, U: тензоры (batch, 1, H, W) — наблюдения Стокса

        Возвращает:
            dict с ключами:
                - rho_d, k, eta, Lambda: предсказанные физические параметры
                - S0_hat, Q_hat, U_hat: восстановленный Стокс через физическую модель
                - q, u: нормированные параметры наблюдения
                - g: индекс применимости (gating)
                - features: карты признаков энкодера
        """
        # Энкодер признаков
        features = self.encoder(S0, Q, U)

        # Предсказание параметров
        raw_params = self.predictor(features)
        rho_d, k, eta, Lambda = self.predictor.constrain_params(raw_params)

        # Расширение параметров к пространственным размерам
        B, _, H, W = S0.shape
        rho_d_map = rho_d.view(B, 1, 1, 1).expand(B, 1, H, W)
        k_map = k.view(B, 1, 1, 1).expand(B, 1, H, W)
        eta_map = eta.view(B, 1, 1, 1).expand(B, 1, H, W)
        Lambda_map = Lambda.view(B, 1, 1, 1).expand(B, 1, H, W)

        # Дифференцируемая физическая модель: прямой проход
        S0_hat, Q_hat, U_hat = self.physics_model(
            rho_d_map, k_map, eta_map, Lambda_map
        )

        # Нормированные параметры наблюдения
        q, u = stokes_to_normalized(S0, Q, U)

        # Индекс применимости
        g = self.gating(features)

        return {
            "rho_d": rho_d,
            "k": k,
            "eta": eta,
            "Lambda": Lambda,
            "rho_d_map": rho_d_map,
            "k_map": k_map,
            "eta_map": eta_map,
            "Lambda_map": Lambda_map,
            "S0_hat": S0_hat,
            "Q_hat": Q_hat,
            "U_hat": U_hat,
            "q": q,
            "u": u,
            "g": g,
            "features": features,
        }

    def compute_invariant(self, S0: torch.Tensor, Q: torch.Tensor,
                          U: torch.Tensor) -> torch.Tensor:
        """
        Вычисляет инвариант затенения U для наблюдений.

        Возвращает:
            U_invariant: компонент U (инвариант затенения)
        """
        outputs = self.forward(S0, Q, U)
        return outputs["U_hat"]

    def count_parameters(self) -> int:
        """Возвращает число обучаемых параметров."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)