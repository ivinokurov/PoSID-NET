"""
Скрипт инференса PoSID-NET
==========================

Загрузка обученной модели и применение к новым наблюдениям Стокса.
Выводит предсказанные физические параметры и инвариант затенения.
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import cfg
from posid_net.model import PoSIDNet
from utils.dataset import SyntheticRoofDataset


def load_model(checkpoint_path: str, device: torch.device) -> PoSIDNet:
    """Загружает модель из чекпоинта."""
    model = PoSIDNet().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Модель загружена из {checkpoint_path}")
    print(f"Эпоха обучения: {checkpoint.get('epoch', 'неизвестно')}")
    print(f"Val loss: {checkpoint.get('val_loss', 'неизвестно'):.4f}")
    return model


def run_inference(model: PoSIDNet, S0: torch.Tensor, Q: torch.Tensor,
                  U: torch.Tensor, device: torch.device) -> dict:
    """Запуск инференса на одном примере."""
    with torch.no_grad():
        outputs = model(S0.to(device), Q.to(device), U.to(device))
    return outputs


def visualize_results(outputs: dict, S0: torch.Tensor, Q: torch.Tensor,
                      U: torch.Tensor, save_path: str = None):
    """Визуализация результатов инференса."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))

    # Наблюдения
    S0_np = S0[0, 0].cpu().numpy()
    Q_np = Q[0, 0].cpu().numpy()
    U_np = U[0, 0].cpu().numpy()

    # Предсказания
    rho_d = outputs["rho_d_map"][0, 0].cpu().numpy()
    k_map = outputs["k_map"][0, 0].cpu().numpy()
    U_hat = outputs["U_hat"][0, 0].cpu().numpy()
    g = outputs["g"][0, 0].cpu().numpy()

    # Наблюдения
    im0 = axes[0, 0].imshow(S0_np, cmap="gray", origin="lower")
    axes[0, 0].set_title("S0 (интенсивность)")
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(Q_np, cmap="RdBu_r", origin="lower")
    axes[0, 1].set_title("Q")
    plt.colorbar(im1, ax=axes[0, 1])

    im2 = axes[0, 2].imshow(U_np, cmap="RdBu_r", origin="lower")
    axes[0, 2].set_title("U (наблюдение)")
    plt.colorbar(im2, ax=axes[0, 2])

    im3 = axes[0, 3].imshow(U_hat, cmap="RdBu_r", origin="lower")
    axes[0, 3].set_title("U_hat (инвариант)")
    plt.colorbar(im3, ax=axes[0, 3])

    # Предсказанные параметры
    im4 = axes[1, 0].imshow(rho_d, cmap="viridis", origin="lower", vmin=0, vmax=1)
    axes[1, 0].set_title("rho_d (альбедо)")
    plt.colorbar(im4, ax=axes[1, 0])

    im5 = axes[1, 1].imshow(k_map, cmap="plasma", origin="lower", vmin=0, vmax=1)
    axes[1, 1].set_title("k (теневой коэффициент)")
    plt.colorbar(im5, ax=axes[1, 1])

    im6 = axes[1, 2].imshow(g, cmap="viridis", origin="lower", vmin=0, vmax=1)
    axes[1, 2].set_title("g (индекс применимости)")
    plt.colorbar(im6, ax=axes[1, 2])

    axes[1, 3].axis("off")

    # Разница U - U_hat
    diff = (U_np - U_hat)
    im7 = axes[2, 0].imshow(diff, cmap="RdBu_r", origin="lower")
    axes[2, 0].set_title("U - U_hat (ошибка)")
    plt.colorbar(im7, ax=axes[2, 0])

    # Гистограмма U
    axes[2, 1].hist(U_hat.flatten(), bins=50, alpha=0.7, label="U_hat")
    axes[2, 1].hist(U_np.flatten(), bins=50, alpha=0.7, label="U")
    axes[2, 1].set_title("Гистограмма U")
    axes[2, 1].legend()

    # Гистограмма g
    axes[2, 2].hist(g.flatten(), bins=50, alpha=0.7)
    axes[2, 2].set_title("Гистограмма g")
    axes[2, 2].axvline(cfg.loss.gating_threshold, color="red",
                       linestyle="--", label="Порог")
    axes[2, 2].legend()

    axes[2, 3].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Результаты сохранены: {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Инференс PoSID-NET")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Путь к чекпоинту модели")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Устройство (cuda/cpu)")
    parser.add_argument("--save-viz", type=str, default=None,
                        help="Путь для сохранения визуализации")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = load_model(args.checkpoint, device)

    # Тестовый пример из синтетического датасета
    dataset = SyntheticRoofDataset(num_scenes=10, seed=42)
    sample = dataset[0]

    S0 = sample["S0"].unsqueeze(0)
    Q = sample["Q"].unsqueeze(0)
    U = sample["U"].unsqueeze(0)

    outputs = run_inference(model, S0, Q, U, device)

    print("\nПредсказанные параметры (скалярные):")
    print(f"  rho_d: {outputs['rho_d'][0].item():.4f}")
    print(f"  k:     {outputs['k'][0].item():.4f}")
    print(f"  eta:   {outputs['eta'][0].item():.4f}")
    print(f"  Lambda: {outputs['Lambda'][0].item():.4f}")
    print(f"  g (mean): {outputs['g'].mean().item():.4f}")

    print("\nИстинные параметры:")
    print(f"  rho_d: {sample['rho_d_scalar'].item():.4f}")
    print(f"  k:     {sample['k_scalar'].item():.4f}")
    print(f"  is_crown: {sample['is_crown'].item():.0f}")

    visualize_results(outputs, S0, Q, U, save_path=args.save_viz)


if __name__ == "__main__":
    main()