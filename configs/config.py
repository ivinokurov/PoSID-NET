"""
Конфигурация PoSID-NET
======================

Параметры физической модели, архитектуры сети, обучения и датасета,
описанные в статье о PoSID-NET.
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional
import math


@dataclass
class PhysicsConfig:
    """Параметры прямой модели Стокса для грани кровли."""

    refractive_index: float = 1.5
    avg_reflectance: Optional[float] = None
    lambda_sky: float = 100.0
    eta: float = 0.8
    rho_max: float = 0.8
    E_sun: float = 1000.0
    E_sky: float = 150.0
    shadow_coefficient: float = 1.0
    kappa_sky_diff: float = 1.0
    kappa_sky_spec: float = 1.0
    slope_alpha_deg: float = 35.0
    aspect_beta_deg: float = 0.0
    sun_zenith_h_deg: float = 30.0
    sun_azimuth_A_deg: float = 90.0

    @property
    def slope_alpha_rad(self) -> float:
        return math.radians(self.slope_alpha_deg)

    @property
    def aspect_beta_rad(self) -> float:
        return math.radians(self.aspect_beta_deg)

    @property
    def sun_zenith_h_rad(self) -> float:
        return math.radians(self.sun_zenith_h_deg)

    @property
    def sun_azimuth_A_rad(self) -> float:
        return math.radians(self.sun_azimuth_A_deg)


@dataclass
class ModelConfig:
    """Параметры архитектуры PoSID-NET."""

    in_channels: int = 3
    out_params: int = 4
    base_filters: int = 32
    encoder_blocks: int = 4
    spin2_equivariant: bool = True
    kernel_size: int = 3
    dropout: float = 0.1
    expected_params_million: float = 0.37
    expected_gflops: float = 4.1


@dataclass
class LossConfig:
    """Веса функций потерь."""

    lambda_rec: float = 1.0
    lambda_art: float = 0.5
    lambda_par: float = 0.5
    lambda_mat: float = 0.3
    lambda_k: float = 0.3
    lambda_cal: float = 0.2
    gating_threshold: float = 0.5


@dataclass
class TrainConfig:
    """Параметры обучения."""

    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_epochs: int = 100
    patience: int = 15
    lr_scheduler: str = "cosine"
    device: str = "cuda"
    seed: int = 42
    num_workers: int = 4
    mixed_precision: bool = True
    synthetic_scenes: int = 12000
    synthetic_crown_ratio: float = 0.7
    synthetic_shadow_ratio: float = 0.3
    drone_frames: int = 1200
    labeled_pairs: int = 320
    validation_pairs: int = 80


@dataclass
class DataConfig:
    """Параметры датасета."""

    image_size: Tuple[int, int] = (256, 256)
    num_materials: int = 4
    albedo_range: Tuple[float, float] = (0.1, 0.9)
    shadow_range: Tuple[float, float] = (0.0, 1.0)
    noise_level: float = 0.01
    synthetic_dir: str = "data/synthetic"
    drone_dir: str = "data/drone"
    labeled_dir: str = "data/labeled"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"


@dataclass
class Config:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict:
        return {
            "physics": self.physics.__dict__,
            "model": self.model.__dict__,
            "loss": self.loss.__dict__,
            "train": self.train.__dict__,
            "data": self.data.__dict__,
        }


cfg = Config()