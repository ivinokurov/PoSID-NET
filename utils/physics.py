"""
Физическая модель direct Stokes (прямая модель Стокса)
=====================================================

Реализует уравнения (eq:S0)--(eq:U) из статьи о PoSID-NET.

Ключевое свойство: при kappa_sky = 1 компонента U не зависит от k
(теневого коэффициента) — это инвариант затенения.

Все операции дифференцируемы для обратного распространения ошибки.
"""

import math
from typing import Tuple, Optional
import torch
import torch.nn as nn


# ============================================================================
# Коэффициенты Френеля (формула eq:ps)
# ============================================================================

def fresnel_coefficients(
    n: float,
    theta_deg: float,
) -> Tuple[float, float, float]:
    """
    Вычисляет коэффициенты отражения Френеля для s- и p-поляризации.

    Возвращает:
        R_s, R_p, R_bar: коэффициенты отражения
    """
    theta = math.radians(theta_deg)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)

    sin_t2 = sin_t / n
    cos_t2 = math.sqrt(max(0.0, 1.0 - sin_t2 ** 2))

    R_s = ((cos_t - n * cos_t2) / (cos_t + n * cos_t2)) ** 2
    R_p = ((n * cos_t - cos_t2) / (n * cos_t + cos_t2)) ** 2
    R_bar = (R_s + R_p) / 2.0

    return R_s, R_p, R_bar


def fresnel_coefficients_tensor(
    n: torch.Tensor,
    theta_deg: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Дифференцируемая версия fresnel_coefficients для тензоров PyTorch."""
    theta = torch.deg2rad(theta_deg)
    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)

    sin_t2 = sin_t / n
    cos_t2 = torch.sqrt(torch.clamp(1.0 - sin_t2 ** 2, min=0.0))

    R_s = ((cos_t - n * cos_t2) / (cos_t + n * cos_t2)) ** 2
    R_p = ((n * cos_t - cos_t2) / (n * cos_t + cos_t2)) ** 2
    R_bar = (R_s + R_p) / 2.0

    return R_s, R_p, R_bar


def compute_polarization_degrees(
    R_s: float,
    R_p: float,
    n: float,
    theta_deg: float,
) -> Tuple[float, float]:
    """Вычисляет степени поляризации p_s (зеркальная) и p_d (диффузная)."""
    theta = math.radians(theta_deg)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    sin_t2 = sin_t / n
    cos_t2 = math.sqrt(max(0.0, 1.0 - sin_t2 ** 2))

    p_s = (R_s - R_p) / (R_s + R_p) if (R_s + R_p) > 0 else 0.0

    numerator = (n - 1.0 / n) ** 2 * sin_t ** 2
    denominator = (
        2.0 + 2.0 * n ** 2
        - (n + 1.0 / n) ** 2 * sin_t ** 2
        + 4.0 * cos_t * math.sqrt(max(0.0, n ** 2 - sin_t ** 2))
    )
    p_d = numerator / denominator if denominator > 0 else 0.0

    return p_s, p_d


# ============================================================================
# Поляризация неба по Рэлею (формула eq:sky)
# ============================================================================

def sky_polarization_degree(
    gamma_deg: float,
    rho_max: float = 0.8,
) -> float:
    """
    Степень поляризации неба по модели Рэлея.

    rho_sky(gamma) = rho_max * sin^2(gamma) / (1 + cos^2(gamma))
    """
    gamma = math.radians(gamma_deg)
    sin_g = math.sin(gamma)
    cos_g = math.cos(gamma)
    return rho_max * (sin_g ** 2) / (1.0 + cos_g ** 2)


# ============================================================================
# Угол между поляризацией неба и плоскостью падения (формула eq:dphi)
# ============================================================================

def compute_delta_phi(
    alpha_deg: float,
    h_deg: float,
    A_deg: float,
) -> Tuple[float, float, float, float]:
    """
    Вычисляет угол Delta phi между азимутом поляризации неба и плоскостью падения.

    Формулы из статьи (eq:dphi):
        sin(Delta phi) = |cos(2*alpha) * cos(h) * cos(A) - sin(2*alpha) * sin(h)| / sin(gamma)
        cos(gamma) = sin(2*alpha) * cos(h) * cos(A) + cos(2*alpha) * sin(h)

    Возвращает:
        delta_phi, gamma, sin_2_delta_phi, cos_2_delta_phi
    """
    alpha = math.radians(alpha_deg)
    h = math.radians(h_deg)
    A = math.radians(A_deg)

    cos_gamma = math.sin(2 * alpha) * math.cos(h) * math.cos(A) + math.cos(2 * alpha) * math.sin(h)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    gamma = math.acos(cos_gamma)

    sin_gamma = math.sin(gamma)
    if abs(sin_gamma) < 1e-10:
        return 0.0, gamma, 0.0, 1.0

    sin_delta_phi = abs(
        math.cos(2 * alpha) * math.cos(h) * math.cos(A) - math.sin(2 * alpha) * math.sin(h)
    ) / sin_gamma
    sin_delta_phi = max(0.0, min(1.0, sin_delta_phi))
    delta_phi = math.asin(sin_delta_phi)

    sin_2_dphi = math.sin(2 * delta_phi)
    cos_2_dphi = math.cos(2 * delta_phi)

    return delta_phi, gamma, sin_2_dphi, cos_2_dphi


# ============================================================================
# Прямая модель Стокса (дифференцируемый слой)
# ============================================================================

class StokesForwardModel(nn.Module):
    """
    Дифференцируемый слой прямой модели Стокса.

    Преобразует физические параметры сцены в наблюдаемый вектор Стокса (S0, Q, U).

    Уравнения из статьи:
        S0 = (rho_d / pi) * (k * E_sun + E_sky) + R_bar * Lambda
        Q  = (rho_d / pi) * (k * E_sun + E_sky) * p_d
           + (rho_d / pi) * eta * E_sky * rho_sky * cos(2*dphi)
           - R_bar * Lambda * p_s * rho_sky * cos(2*dphi)
        U  = (rho_d / pi) * eta * E_sky * rho_sky * sin(2*dphi)
           - R_bar * Lambda * p_s * rho_sky * sin(2*dphi)

    При kappa_sky = 1 компонента U не зависит от k — инвариант затенения.
    """

    def __init__(self, physics_config):
        super().__init__()
        self.cfg = physics_config

        self.n = torch.tensor(physics_config.refractive_index, dtype=torch.float32)
        self.E_sun = torch.tensor(physics_config.E_sun, dtype=torch.float32)
        self.E_sky = torch.tensor(physics_config.E_sky, dtype=torch.float32)
        self.lambda_sky = torch.tensor(physics_config.lambda_sky, dtype=torch.float32)
        self.eta = torch.tensor(physics_config.eta, dtype=torch.float32)
        self.rho_max = torch.tensor(physics_config.rho_max, dtype=torch.float32)
        self.kappa_diff = torch.tensor(physics_config.kappa_sky_diff, dtype=torch.float32)
        self.kappa_spec = torch.tensor(physics_config.kappa_sky_spec, dtype=torch.float32)

        self.alpha_deg = physics_config.slope_alpha_deg
        self.h_deg = physics_config.sun_zenith_h_deg
        self.A_deg = physics_config.sun_azimuth_A_deg

        R_s, R_p, R_bar = fresnel_coefficients(
            physics_config.refractive_index, physics_config.slope_alpha_deg
        )
        p_s, p_d = compute_polarization_degrees(
            R_s, R_p, physics_config.refractive_index, physics_config.slope_alpha_deg
        )
        self.register_buffer("p_s", torch.tensor(p_s, dtype=torch.float32))
        self.register_buffer("p_d", torch.tensor(p_d, dtype=torch.float32))
        self.register_buffer("R_bar", torch.tensor(R_bar, dtype=torch.float32))

        _, gamma, sin_2_dphi, cos_2_dphi = compute_delta_phi(
            physics_config.slope_alpha_deg,
            physics_config.sun_zenith_h_deg,
            physics_config.sun_azimuth_A_deg,
        )
        self.register_buffer("gamma", torch.tensor(gamma, dtype=torch.float32))
        self.register_buffer("sin_2_dphi", torch.tensor(sin_2_dphi, dtype=torch.float32))
        self.register_buffer("cos_2_dphi", torch.tensor(cos_2_dphi, dtype=torch.float32))

        rho_sky = sky_polarization_degree(
            math.degrees(float(self.gamma)), float(self.rho_max)
        )
        self.register_buffer("rho_sky", torch.tensor(rho_sky, dtype=torch.float32))

    def forward(
        self,
        rho_d: torch.Tensor,
        k: torch.Tensor,
        eta: Optional[torch.Tensor] = None,
        Lambda: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Прямой проход модели Стокса.

        Возвращает:
            S0, Q, U: компоненты вектора Стокса
        """
        batch_shape = rho_d.shape

        if eta is None:
            eta = self.eta.expand(batch_shape)
        if Lambda is None:
            Lambda = self.lambda_sky.expand(batch_shape)

        device = rho_d.device
        eta = eta.to(device)
        Lambda = Lambda.to(device)
        kappa_diff = self.kappa_diff.to(device)
        kappa_spec = self.kappa_spec.to(device)
        p_s = self.p_s.to(device)
        p_d = self.p_d.to(device)
        R_bar = self.R_bar.to(device)
        rho_sky = self.rho_sky.to(device)
        sin_2_dphi = self.sin_2_dphi.to(device)
        cos_2_dphi = self.cos_2_dphi.to(device)
        E_sun = self.E_sun.to(device)
        E_sky = self.E_sky.to(device)
        pi = torch.pi

        T = k * E_sun + kappa_diff * E_sky

        S0 = (rho_d / pi) * T + R_bar * kappa_spec * Lambda

        Q_diffuse = (rho_d / pi) * T * p_d
        Q_sky = (rho_d / pi) * eta * E_sky * rho_sky * cos_2_dphi
        U_sky = (rho_d / pi) * eta * E_sky * rho_sky * sin_2_dphi
        Q_specular = -R_bar * kappa_spec * Lambda * p_s * rho_sky * cos_2_dphi
        U_specular = -R_bar * kappa_spec * Lambda * p_s * rho_sky * sin_2_dphi

        Q = Q_diffuse + Q_sky + Q_specular
        U = U_sky + U_specular

        return S0, Q, U

    def compute_invariant_U(
        self,
        rho_d: torch.Tensor,
        k: torch.Tensor,
        eta: Optional[torch.Tensor] = None,
        Lambda: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Вычисляет только компонент U — инвариант затенения."""
        _, _, U = self.forward(rho_d, k, eta, Lambda)
        return U

    def get_invariant_condition(self) -> float:
        """Возвращает sin(2*Delta phi) — условие информативности инварианта."""
        return float(self.sin_2_dphi)


# ============================================================================
# Нормализованные параметры q, u (инвариантные к экспозиции)
# ============================================================================

def stokes_to_normalized(
    S0: torch.Tensor,
    Q: torch.Tensor,
    U: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Переводит компоненты Стокса в нормированные параметры q = Q/S0, u = U/S0.

    Нормированные параметры инвариантны к экспозиции.
    """
    q = Q / (S0 + eps)
    u = U / (S0 + eps)
    return q, u


def degree_of_polarization(
    Q: torch.Tensor,
    U: torch.Tensor,
    S0: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Степень поляризации p = sqrt(Q^2 + U^2) / S0.

    Как показано в статье, по однопиксельной степени поляризации задача
    неразрешима при eta = 0.
    """
    p = torch.sqrt(Q ** 2 + U ** 2 + eps) / (S0 + eps)
    return p


def angle_of_polarization(
    Q: torch.Tensor,
    U: torch.Tensor,
) -> torch.Tensor:
    """Угол поляризации phi = 0.5 * arctan2(U, Q)."""
    phi = 0.5 * torch.atan2(U, Q)
    return phi


# ============================================================================
# Спин-2 преобразование (для эквивариантных свёрток)
# ============================================================================

def spin2_rotate(
    Q: torch.Tensor,
    U: torch.Tensor,
    psi_deg: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Поворот пары (Q, U) на угол psi (спин-2 преобразование).

    Q' = Q * cos(2*psi) + U * sin(2*psi)
    U' = -Q * sin(2*psi) + U * cos(2*psi)
    """
    psi = math.radians(psi_deg)
    cos_2psi = math.cos(2 * psi)
    sin_2psi = math.sin(2 * psi)

    Q_rot = Q * cos_2psi + U * sin_2psi
    U_rot = -Q * sin_2psi + U * cos_2psi

    return Q_rot, U_rot