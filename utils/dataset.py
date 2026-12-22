"""
Генерация и загрузка датасета для PoSID-NET
============================================

Состав датасета (из статьи):
    - 12 000 синтетических сцен (70% кроны, 30% сплошные тени)
    - 6 стендовых образцов (4 материала)
    - 1 200 кадров с БПЛА
    - 320 размеченных пар
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, Dict, List

from configs.config import cfg
from utils.physics import (
    fresnel_coefficients,
    compute_polarization_degrees,
    compute_delta_phi,
    sky_polarization_degree,
    stokes_to_normalized,
)


class SyntheticRoofDataset(Dataset):
    def __init__(self, num_scenes: int = 12000,
                 image_size: Tuple[int, int] = (256, 256),
                 crown_ratio: float = 0.7,
                 shadow_ratio: float = 0.3,
                 seed: int = 42,
                 physics_config=None):
        super().__init__()
        self.num_scenes = num_scenes
        self.image_size = image_size
        self.crown_ratio = crown_ratio
        self.shadow_ratio = shadow_ratio
        self.seed = seed
        self.physics_cfg = physics_config or cfg.physics

        np.random.seed(seed)
        torch.manual_seed(seed)

        self._precompute_physics()
        self.scenes = self._generate_all_scenes()

    def _precompute_physics(self):
        self.n = self.physics_cfg.refractive_index
        self.E_sun = self.physics_cfg.E_sun
        self.E_sky = self.physics_cfg.E_sky
        self.lambda_sky = self.physics_cfg.lambda_sky
        self.eta = self.physics_cfg.eta
        self.rho_max = self.physics_cfg.rho_max
        self.alpha_deg = self.physics_cfg.slope_alpha_deg
        self.h_deg = self.physics_cfg.sun_zenith_h_deg
        self.A_deg = self.physics_cfg.sun_azimuth_A_deg

        R_s, R_p, R_bar = fresnel_coefficients(self.n, self.alpha_deg)
        self.p_s, self.p_d = compute_polarization_degrees(
            R_s, R_p, self.n, self.alpha_deg
        )
        self.R_bar = R_bar

        _, self.gamma, self.sin_2_dphi, self.cos_2_dphi = compute_delta_phi(
            self.alpha_deg, self.h_deg, self.A_deg
        )
        self.rho_sky = sky_polarization_degree(
            np.degrees(self.gamma), self.rho_max
        )

    def _generate_single_scene(self, idx: int) -> Dict:
        H, W = self.image_size
        is_crown = np.random.rand() < self.crown_ratio

        if is_crown:
            albedo = np.random.uniform(0.1, 0.9, (H, W))
            k = np.random.uniform(0.1, 0.9, (H, W))
            shadow_mask = np.random.rand(H, W) > 0.5
            k[shadow_mask] = np.random.uniform(0.0, 0.3, np.sum(shadow_mask))
        else:
            albedo = np.random.uniform(0.1, 0.5, (H, W))
            k = np.random.uniform(0.0, 0.4, (H, W))

        num_material_regions = np.random.randint(2, 6)
        for _ in range(num_material_regions):
            y = np.random.randint(0, H)
            x = np.random.randint(0, W)
            size = np.random.randint(20, 80)
            new_albedo = np.random.uniform(0.1, 0.9)
            y_end = min(H, y + size)
            x_end = min(W, x + size)
            albedo[y:y_end, x:x_end] = new_albedo

        rho_d_scene = np.mean(albedo)
        k_scene = np.mean(k)
        eta_scene = self.eta
        Lambda_scene = self.lambda_sky

        S0, Q, U = self._compute_stokes_map(albedo, k)

        q, u = stokes_to_normalized(
            torch.from_numpy(S0).float(),
            torch.from_numpy(Q).float(),
            torch.from_numpy(U).float(),
        )

        scene = {
            "S0": S0.astype(np.float32),
            "Q": Q.astype(np.float32),
            "U": U.astype(np.float32),
            "q": q.numpy().astype(np.float32),
            "u": u.numpy().astype(np.float32),
            "rho_d": albedo.astype(np.float32),
            "k": k.astype(np.float32),
            "eta": np.full((H, W), eta_scene, dtype=np.float32),
            "Lambda": np.full((H, W), Lambda_scene, dtype=np.float32),
            "is_crown": np.float32(is_crown),
            "rho_d_scalar": np.float32(rho_d_scene),
            "k_scalar": np.float32(k_scene),
        }

        return scene

    def _compute_stokes_map(self, rho_d_map: np.ndarray,
                            k_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pi = np.pi
        H, W = rho_d_map.shape
        T = k_map * self.E_sun + self.E_sky
        S0 = (rho_d_map / pi) * T + self.R_bar * self.lambda_sky
        Q_diffuse = (rho_d_map / pi) * T * self.p_d
        Q_sky = (rho_d_map / pi) * self.eta * self.E_sky * self.rho_sky * self.cos_2_dphi
        Q_specular = -self.R_bar * self.lambda_sky * self.p_s * self.rho_sky * self.cos_2_dphi
        Q = Q_diffuse + Q_sky + Q_specular
        U_sky = (rho_d_map / pi) * self.eta * self.E_sky * self.rho_sky * self.sin_2_dphi
        U_specular = -self.R_bar * self.lambda_sky * self.p_s * self.rho_sky * self.sin_2_dphi
        U = U_sky + U_specular
        noise_level = cfg.data.noise_level
        S0 += np.random.normal(0, noise_level * np.mean(S0), S0.shape)
        Q += np.random.normal(0, noise_level * np.mean(np.abs(Q)), Q.shape)
        U += np.random.normal(0, noise_level * np.mean(np.abs(U)), U.shape)
        return S0, Q, U

    def _generate_all_scenes(self) -> List[Dict]:
        scenes = []
        for i in range(self.num_scenes):
            scene = self._generate_single_scene(i)
            scenes.append(scene)
        return scenes

    def __len__(self) -> int:
        return self.num_scenes

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        scene = self.scenes[idx]
        item = {
            "S0": torch.from_numpy(scene["S0"][np.newaxis, ...]),
            "Q": torch.from_numpy(scene["Q"][np.newaxis, ...]),
            "U": torch.from_numpy(scene["U"][np.newaxis, ...]),
            "q": torch.from_numpy(scene["q"][np.newaxis, ...]),
            "u": torch.from_numpy(scene["u"][np.newaxis, ...]),
            "rho_d": torch.from_numpy(scene["rho_d"][np.newaxis, ...]),
            "k": torch.from_numpy(scene["k"][np.newaxis, ...]),
            "eta": torch.from_numpy(scene["eta"][np.newaxis, ...]),
            "Lambda": torch.from_numpy(scene["Lambda"][np.newaxis, ...]),
            "is_crown": torch.tensor(scene["is_crown"]),
            "rho_d_scalar": torch.tensor(scene["rho_d_scalar"]),
            "k_scalar": torch.tensor(scene["k_scalar"]),
        }
        return item


class UnlabeledRoofDataset(Dataset):
    def __init__(self, num_samples: int = 1000,
                 image_size: Tuple[int, int] = (256, 256),
                 seed: int = 42):
        super().__init__()
        self.synthetic = SyntheticRoofDataset(
            num_scenes=num_samples,
            image_size=image_size,
            seed=seed,
        )

    def __len__(self) -> int:
        return len(self.synthetic)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.synthetic[idx]
        return {
            "S0": item["S0"],
            "Q": item["Q"],
            "U": item["U"],
            "q": item["q"],
            "u": item["u"],
        }


class LabeledPairDataset(Dataset):
    def __init__(self, num_pairs: int = 320,
                 image_size: Tuple[int, int] = (256, 256),
                 seed: int = 42):
        super().__init__()
        self.num_pairs = num_pairs
        self.image_size = image_size
        self.seed = seed
        np.random.seed(seed)
        self.pairs = self._generate_pairs()

    def _generate_pairs(self) -> List[Dict]:
        pairs = []
        for i in range(self.num_pairs):
            H, W = self.image_size
            albedo_shadow = np.random.uniform(0.6, 0.9, (H, W))
            k_shadow = np.random.uniform(0.1, 0.4, (H, W))
            albedo_low = np.random.uniform(0.1, 0.3, (H, W))
            k_low = np.random.uniform(0.7, 1.0, (H, W))
            S0_s, Q_s, U_s = self._stokes_from_params(albedo_shadow, k_shadow)
            S0_l, Q_l, U_l = self._stokes_from_params(albedo_low, k_low)
            pairs.append({
                "S0_shadow": S0_s[np.newaxis, ...].astype(np.float32),
                "Q_shadow": Q_s[np.newaxis, ...].astype(np.float32),
                "U_shadow": U_s[np.newaxis, ...].astype(np.float32),
                "S0_low_albedo": S0_l[np.newaxis, ...].astype(np.float32),
                "Q_low_albedo": Q_l[np.newaxis, ...].astype(np.float32),
                "U_low_albedo": U_l[np.newaxis, ...].astype(np.float32),
                "label": np.float32(0.0),
            })
        return pairs

    def _stokes_from_params(self, rho_d_map: np.ndarray,
                            k_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pi = np.pi
        n = cfg.physics.refractive_index
        E_sun = cfg.physics.E_sun
        E_sky = cfg.physics.E_sky
        lambda_sky = cfg.physics.lambda_sky
        alpha_deg = cfg.physics.slope_alpha_deg
        eta = cfg.physics.eta
        rho_max = cfg.physics.rho_max
        h_deg = cfg.physics.sun_zenith_h_deg
        A_deg = cfg.physics.sun_azimuth_A_deg

        R_s, R_p, R_bar = fresnel_coefficients(n, alpha_deg)
        p_s, p_d = compute_polarization_degrees(R_s, R_p, n, alpha_deg)
        _, gamma, sin_2_dphi, cos_2_dphi = compute_delta_phi(alpha_deg, h_deg, A_deg)
        rho_sky = sky_polarization_degree(np.degrees(gamma), rho_max)

        T = k_map * E_sun + E_sky
        S0 = (rho_d_map / pi) * T + R_bar * lambda_sky
        Q_diffuse = (rho_d_map / pi) * T * p_d
        Q_sky = (rho_d_map / pi) * eta * E_sky * rho_sky * cos_2_dphi
        Q_specular = -R_bar * lambda_sky * p_s * rho_sky * cos_2_dphi
        Q = Q_diffuse + Q_sky + Q_specular
        U_sky = (rho_d_map / pi) * eta * E_sky * rho_sky * sin_2_dphi
        U_specular = -R_bar * lambda_sky * p_s * rho_sky * sin_2_dphi
        U = U_sky + U_specular
        return S0, Q, U

    def __len__(self) -> int:
        return self.num_pairs

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pair = self.pairs[idx]
        return {
            "S0_shadow": torch.from_numpy(pair["S0_shadow"]),
            "Q_shadow": torch.from_numpy(pair["Q_shadow"]),
            "U_shadow": torch.from_numpy(pair["U_shadow"]),
            "S0_low_albedo": torch.from_numpy(pair["S0_low_albedo"]),
            "Q_low_albedo": torch.from_numpy(pair["Q_low_albedo"]),
            "U_low_albedo": torch.from_numpy(pair["U_low_albedo"]),
            "label": torch.tensor(pair["label"]),
        }


def create_dataloaders(batch_size: int = 16,
                       num_workers: int = 4,
                       synthetic_scenes: int = 12000,
                       labeled_pairs: int = 320,
                       validation_pairs: int = 80,
                       image_size: Tuple[int, int] = (256, 256)):
    train_dataset = SyntheticRoofDataset(
        num_scenes=synthetic_scenes,
        image_size=image_size,
        crown_ratio=cfg.train.synthetic_crown_ratio,
        shadow_ratio=cfg.train.synthetic_shadow_ratio,
        seed=cfg.train.seed,
    )

    val_dataset = SyntheticRoofDataset(
        num_scenes=validation_pairs,
        image_size=image_size,
        seed=cfg.train.seed + 1,
    )

    test_dataset = SyntheticRoofDataset(
        num_scenes=validation_pairs,
        image_size=image_size,
        seed=cfg.train.seed + 2,
    )

    labeled_dataset = LabeledPairDataset(
        num_pairs=labeled_pairs,
        image_size=image_size,
        seed=cfg.train.seed + 3,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )

    labeled_loader = DataLoader(
        labeled_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, labeled_loader