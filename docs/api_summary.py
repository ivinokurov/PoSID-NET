"""PoSID-NET: Основная документация API
=====================================

Краткое описание классов и функций для быстрого старта.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
from configs.config import cfg
from posid_net.model import PoSIDNet
from posid_net.losses import PoSIDLoss
from utils.physics import StokesForwardModel, fresnel_coefficients


# ============================================================================
# Класс модели PoSID-NET
# ============================================================================

class PoSIDNet(nn.Module):
    """
    Полная модель PoSID-NET для инверсии поляризационной модели отражения.

    Forward pass: S0, Q, U -> (ρ_d, k, η, Λ, S0_hat, Q_hat, U_hat, g)

    Пример:
        model = PoSIDNet()
        out = model(S0, Q, U)
        rho_d = out['rho_d']
    """

    def __init__(self, physics_cfg=None, model_cfg=None):
        super().__init__()
        self.physics_cfg = physics_cfg or cfg.physics
        self.model_cfg = model_cfg or cfg.model
        self.encoder = StokesEncoder(spin2=self.model_cfg.spin2_equivariant)
        self.predictor = ParameterPredictor(
            in_channels=self.encoder.out_channels,
            num_params=self.model_cfg.out_params)
        self.gating = GatingModule(in_channels=self.encoder.out_channels)
        self.physics = StokesForwardModel(self.physics_cfg)

    def forward(self, S0, Q, U):
        features = self.encoder(S0, Q, U)
        raw = self.predictor(features)
        rho_d, k, eta, Lambda = self.predictor.constrain_params(raw)
        B, _, H, W = S0.shape
        rm = {k: v.view(1, 1, 1, 1).expand(B, 1, H, W)
              for k, v in zip(['rho_d', 'k', 'eta', 'Lambda'],
                      [rho_d, k, eta, Lambda])}
        S0_hat, Q_hat, U_hat = self.physics(rm['rho_d'], rm['k'],
                                            rm['eta'], rm['Lambda'])
        q, u = stokes_to_normalized(S0, Q, U)
        g = self.gating(features)
        return {'rho_d': rho_d, 'k': k, 'eta': eta, 'Lambda': Lambda,
                'S0_hat': S0_hat, 'Q_hat': Q_hat, 'U_hat': U_hat,
                'q': q, 'u': u, 'g': g, 'features': features}


# ============================================================================
# Вспомогательные функции
# ============================================================================

def stokes_to_normalized(S0, Q, U, eps=1e-8):
    """Нормированные параметры q=Q/S0, u=U/S0, инвариантны к экспозиции."""
    return Q / (S0 + eps), U / (S0 + eps)


def degree_of_polarization(Q, U, S0, eps=1e-8):
    """Степень поляризации p = sqrt(Q²+U²)/S0."""
    return torch.sqrt(Q**2 + U**2 + eps) / (S0 + eps)


def spin2_rotate(Q, U, psi_deg):
    """Поворот пары (Q,U) на угол psi (спин-2 преобразование)."""
    import math
    psi = math.radians(psi_deg)
    c, s = math.cos(2 * psi), math.sin(2 * psi)
    return Q * c + U * s, -Q * s + U * c


# ============================================================================
# Функции потерь
# ============================================================================

class PoSIDLoss:
    """Полный набор функций потерь PoSID-NET."""

    def __init__(self, **kw):
        from posid_net.losses import (
            ReconstructionLoss, DoFPArtifactLoss,
            ParameterConsistencyLoss, MaterialPiecewiseLoss,
            ShadowCoefficientLoss, CalibrationLoss)
        self.rec = ReconstructionLoss(kw.get('lambda_rec', 1.0))
        self.art = DoFPArtifactLoss(kw.get('lambda_art', 0.5))
        self.par = ParameterConsistencyLoss(kw.get('lambda_par', 0.5))
        self.mat = MaterialPiecewiseLoss(kw.get('lambda_mat', 0.3))
        self.k = ShadowCoefficientLoss(kw.get('lambda_k', 0.3))
        self.cal = CalibrationLoss(kw.get('lambda_cal', 0.2))

    def __call__(self, out, S0, Q, U, edge=None):
        r = self.rec(S0, Q, U, out['S0_hat'], out['Q_hat'], out['U_hat'])
        a = self.art(Q, U, S0)
        p = self.par(out['rho_d'], out['k'], out['eta'], out['Lambda'])
        m = self.mat(out['rho_d_map'], edge)
        ki = self.k(out['k_map'])
        c = self.cal(S0, Q, U, out['S0_hat'], out['Q_hat'], out['U_hat'], out['g'])
        return {'loss': r + a + p + m + ki + c,
                'rec': r, 'art': a, 'par': p, 'mat': m, 'k': ki, 'cal': c}


# ============================================================================
# Конфигурация cfg
# ============================================================================

# cfg.physics - PhysicsConfig: refractive_index, E_sun, E_sky, lambda_sky, eta, rho_max,
#                   slope_alpha_deg, h_deg, A_deg, kappa_sky_diff, kappa_sky_spec
# cfg.model - ModelConfig: in_channels, out_params, base_filters, encoder_blocks,
#                   spin2_equivariant, kernel_size, dropout, expected_params_million
# cfg.loss - LossConfig: lambda_rec, lambda_art, lambda_par, lambda_mat, lambda_k, lambda_cal
# cfg.train - TrainConfig: batch_size, learning_rate, weight_decay, num_epochs,
#              patience, lr_scheduler, device, seed, num_workers, mixed_precision
# cfg.data - DataConfig: image_size, num_materials, albedo_range, shadow_range,
#                noise_level, директории данных
"""
"""
