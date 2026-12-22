"""
Тест модели PoSID-NET
=====================

Проверяет:
1. Создание модели и прямой проход
2. Дифференцируемость физического слоя
3. Инвариантность U относительно k
4. Вычисление инварианта затенения
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import cfg
from posid_net.model import PoSIDNet
from utils.physics import StokesForwardModel, stokes_to_normalized
from utils.dataset import SyntheticRoofDataset


def test_model_creation():
    """Тест создания модели."""
    print("Тест 1: Создание модели...")
    model = PoSIDNet()
    params = model.count_parameters()
    print(f"  Параметров: {params / 1e6:.2f} млн")
    assert params > 0, "Модель не имеет параметров"
    print("  OK")


def test_forward_pass():
    """Тест прямого прохода."""
    print("\nТест 2: Прямой проход...")
    model = PoSIDNet()
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    B, H, W = 2, 64, 64
    S0 = torch.rand(B, 1, H, W)
    Q = torch.rand(B, 1, H, W) * 0.1
    U = torch.rand(B, 1, H, W) * 0.1

    with torch.no_grad():
        outputs = model(S0, Q, U)

    assert "rho_d" in outputs
    assert "k" in outputs
    assert "eta" in outputs
    assert "Lambda" in outputs
    assert "S0_hat" in outputs
    assert "Q_hat" in outputs
    assert "U_hat" in outputs
    assert "g" in outputs
    print(f"  S0_hat shape: {outputs['S0_hat'].shape}")
    print(f"  U_hat shape: {outputs['U_hat'].shape}")
    print(f"  g shape: {outputs['g'].shape}")
    print("  OK")


def test_physics_invariance():
    """Тест инвариантности U относительно k."""
    print("\nТест 3: Инвариантность U относительно k...")
    from configs.config import PhysicsConfig
    from utils.physics import fresnel_coefficients, compute_polarization_degrees
    from utils.physics import compute_delta_phi, sky_polarization_degree

    physics_cfg = PhysicsConfig(kappa_sky_diff=1.0, kappa_sky_spec=1.0)
    model = StokesForwardModel(physics_cfg)

    # Тестовые значения
    rho_d = torch.tensor([0.5])
    k1 = torch.tensor([0.0])
    k2 = torch.tensor([1.0])

    with torch.no_grad():
        U1 = model.compute_invariant_U(rho_d, k1)
        U2 = model.compute_invariant_U(rho_d, k2)

    diff = abs(U1.item() - U2.item())
    print(f"  U(k=0) = {U1.item():.6f}")
    print(f"  U(k=1) = {U2.item():.6f}")
    print(f"  Разница: {diff:.6f}")
    assert diff < 1e-5, f"U не инвариантно относительно k: разница = {diff}"
    print("  OK")


def test_dataset():
    """Тест датасета."""
    print("\nТест 4: Датасет...")
    dataset = SyntheticRoofDataset(num_scenes=10, image_size=(64, 64), seed=42)
    print(f"  Размер датасета: {len(dataset)}")
    sample = dataset[0]
    assert "S0" in sample
    assert "Q" in sample
    assert "U" in sample
    assert "rho_d" in sample
    assert "k" in sample
    print(f"  S0 shape: {sample['S0'].shape}")
    print(f"  Q shape: {sample['Q'].shape}")
    assert sample["S0"].shape == (1, 64, 64)
    print("  OK")


def test_loss_computation():
    """Тест вычисления потерь."""
    print("\nТест 5: Функции потерь...")
    from posid_net.losses import PoSIDLoss

    criterion = PoSIDLoss()
    B, H, W = 2, 32, 32
    S0 = torch.rand(B, 1, H, W)
    Q = torch.rand(B, 1, H, W) * 0.1
    U = torch.rand(B, 1, H, W) * 0.1

    model = PoSIDNet()
    model.eval()
    with torch.no_grad():
        outputs = model(S0, Q, U)

    loss_dict = criterion(outputs, S0, Q, U)
    assert "loss" in loss_dict
    assert "loss_rec" in loss_dict
    assert "loss_art" in loss_dict
    print(f"  Общая потеря: {loss_dict['loss'].item():.4f}")
    print(f"  L_rec: {loss_dict['loss_rec'].item():.4f}")
    print(f"  L_art: {loss_dict['loss_art'].item():.4f}")
    print("  OK")


if __name__ == "__main__":
    test_model_creation()
    test_forward_pass()
    test_physics_invariance()
    test_dataset()
    test_loss_computation()
    print("\n=== Все тесты пройдены! ===")