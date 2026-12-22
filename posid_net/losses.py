"""
Функции потерь для PoSID-NET
============================

Из статьи (раздел sec:loss):
    L_rec — восстановление Стокса (разностное)
    L_art — артефакт DoFP (ложная поляризация от прореживания каналов)
    L_par — параметрическая потеря (физическая консистентность)
    L_mat — потери материала (кусочное постоянство альбедо)
    L_k   — потери теневого коэффициента
    L_cal — калибровочная потеря
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from configs.config import cfg


class ReconstructionLoss(nn.Module):
    def __init__(self, lambda_rec: float = 1.0):
        super().__init__()
        self.lambda_rec = lambda_rec

    def forward(self, S0, Q, U, S0_hat, Q_hat, U_hat):
        loss_S0 = F.mse_loss(S0, S0_hat)
        loss_Q = F.mse_loss(Q, Q_hat)
        loss_U = F.mse_loss(U, U_hat)
        return self.lambda_rec * (loss_S0 + loss_Q + loss_U)


class DoFPArtifactLoss(nn.Module):
    def __init__(self, lambda_art: float = 0.5):
        super().__init__()
        self.lambda_art = lambda_art

    def forward(self, Q, U, S0):
        p = torch.sqrt(Q ** 2 + U ** 2 + 1e-8) / (S0 + 1e-8)
        grad_S0 = (torch.abs(S0[:, :, :-1, :] - S0[:, :, 1:, :]) +
                   torch.abs(S0[:, :, :, :-1] - S0[:, :, :, 1:]))
        p_crop = p[:, :, :-1, :-1]
        loss_art = torch.mean(p_crop * (grad_S0.mean(dim=(2, 3), keepdim=True) + 1e-8))
        return self.lambda_art * loss_art


class ParameterConsistencyLoss(nn.Module):
    def __init__(self, lambda_par: float = 0.5):
        super().__init__()
        self.lambda_par = lambda_par

    def forward(self, rho_d, k, eta, Lambda):
        loss_rho = torch.mean(torch.relu(rho_d - 1.0) + torch.relu(-rho_d))
        loss_k = torch.mean(torch.relu(k - 1.0) + torch.relu(-k))
        loss_eta = torch.mean(torch.relu(eta - 1.0) + torch.relu(-eta))
        loss_Lambda = torch.mean(torch.relu(-Lambda + 0.01))
        return self.lambda_par * (loss_rho + loss_k + loss_eta + loss_Lambda)


class MaterialPiecewiseLoss(nn.Module):
    def __init__(self, lambda_mat: float = 0.3):
        super().__init__()
        self.lambda_mat = lambda_mat

    def forward(self, rho_d_map, edge_mask=None):
        grad_rho_x = torch.abs(rho_d_map[:, :, :, :-1] - rho_d_map[:, :, :, 1:])
        grad_rho_y = torch.abs(rho_d_map[:, :, :-1, :] - rho_d_map[:, :, 1:, :])
        grad_rho = grad_rho_x + grad_rho_y

        if edge_mask is not None:
            edge_crop = edge_mask[:, :, :-1, :-1]
            grad_rho = grad_rho * (1.0 - edge_crop)

        loss_mat = torch.mean(grad_rho)
        return self.lambda_mat * loss_mat


class ShadowCoefficientLoss(nn.Module):
    def __init__(self, lambda_k: float = 0.3):
        super().__init__()
        self.lambda_k = lambda_k

    def forward(self, k_map):
        grad_k_x = torch.abs(k_map[:, :, :, :-1] - k_map[:, :, :, 1:])
        grad_k_y = torch.abs(k_map[:, :, :-1, :] - k_map[:, :, 1:, :])
        loss_k = torch.mean(grad_k_x + grad_k_y)
        return self.lambda_k * loss_k


class CalibrationLoss(nn.Module):
    def __init__(self, lambda_cal: float = 0.2):
        super().__init__()
        self.lambda_cal = lambda_cal

    def forward(self, S0, Q, U, S0_hat, Q_hat, U_hat, g):
        diff_S0 = torch.abs(S0 - S0_hat)
        diff_Q = torch.abs(Q - Q_hat)
        diff_U = torch.abs(U - U_hat)
        weights = g.expand_as(diff_S0)
        loss_cal = torch.mean(weights * (diff_S0 + diff_Q + diff_U))
        return self.lambda_cal * loss_cal


class PoSIDLoss(nn.Module):
    def __init__(self, loss_config=None):
        super().__init__()
        self.cfg = loss_config or cfg.loss

        self.loss_rec = ReconstructionLoss(self.cfg.lambda_rec)
        self.loss_art = DoFPArtifactLoss(self.cfg.lambda_art)
        self.loss_par = ParameterConsistencyLoss(self.cfg.lambda_par)
        self.loss_mat = MaterialPiecewiseLoss(self.cfg.lambda_mat)
        self.loss_k = ShadowCoefficientLoss(self.cfg.lambda_k)
        self.loss_cal = CalibrationLoss(self.cfg.lambda_cal)

    def forward(self, outputs, S0, Q, U, edge_mask=None):
        loss_rec = self.loss_rec(
            S0, Q, U,
            outputs["S0_hat"], outputs["Q_hat"], outputs["U_hat"]
        )
        loss_art = self.loss_art(Q, U, S0)
        loss_par = self.loss_par(
            outputs["rho_d"], outputs["k"],
            outputs["eta"], outputs["Lambda"]
        )
        loss_mat = self.loss_mat(outputs["rho_d_map"], edge_mask)
        loss_k = self.loss_k(outputs["k_map"])
        loss_cal = self.loss_cal(
            S0, Q, U,
            outputs["S0_hat"], outputs["Q_hat"], outputs["U_hat"],
            outputs["g"]
        )

        total_loss = (loss_rec + loss_art + loss_par +
                      loss_mat + loss_k + loss_cal)

        return {
            "loss": total_loss,
            "loss_rec": loss_rec,
            "loss_art": loss_art,
            "loss_par": loss_par,
            "loss_mat": loss_mat,
            "loss_k": loss_k,
            "loss_cal": loss_cal,
        }