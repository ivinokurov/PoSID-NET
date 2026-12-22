# PoSID-NET — Поляризационный инвариант затенения для разделения тени и низкого альбедо кровли на аэрофотоснимках

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Описание

Тени от крон деревьев на скатных кровлях и тёмное кровельное покрытие дают близкую яркость на аэрофотоснимках, что приводит к ошибкам сегментации зданий. **PoSID-NET** — это нейросеть с дифференцируемым физическим слоем, которая инвертирует поляризационную модель отражения и восстанавливает физические параметры сцены (альбедо, теневой коэффициент, сохранение поляризации, яркость неба) по наблюдаемому вектору Стокса.

### Ключевая идея

В системе координат, связанной с плоскостью падения, компонента **U** вектора Стокса не зависит от теневого коэффициента `k` (при допущении частичного неперекрытия неба окcludером) и пропорциональна альбедо в диффузном приближении. Это **инвариант затенения**, который позволяет различить тень от низкоальбедного покрытия — двух причин затемнения с близкой яркостью.

В отличие от подходов, использующих степень поляризации как признак (что неразрешимо при неполяризованном диффузном отклике, $\eta=0$), PoSID-NET опирается именно на этот физический инвариант.

## Архитектура

PoSID-NET состоит из четырёх компонентов:

| Компонент | Модуль | Назначение |
|-----------|--------|------------|
| **R** | `StokesEncoder` | Энкодер признаков из наблюдений Стокса (S0, Q, U) со спин-2 эквивариантностью |
| **P** | `ParameterPredictor` | Предсказание физических параметров (ρ_d, k, η, Λ) |
| **D** | `StokesForwardModel` | Дифференцируемая физическая модель Стокса в контуре обучения |
| **C** | `GatingModule` | Самооценка применимости через индекс gating `g` |

<p align="center">
  <img src="images/posidnet_arch.pdf" alt="Архитектура PoSID-NET" width="600">
</p>

### Физическая модель (прямая модель Стокса)

Прямая модель описывается уравнениями:

$$
\begin{aligned}
S_0 &= \frac{\rho_d}{\pi} \left( k E_{\odot} + E_{\text{sky}} \right) + \bar{R} \, \Lambda, \\
Q &= \frac{\rho_d}{\pi} \left( k E_{\odot} + E_{\text{sky}} \right) p_d
    + \frac{\rho_d}{\pi} \eta E_{\text{sky}} \rho_{\text{sky}} \cos(2\Delta\varphi)
    - \bar{R} \, \Lambda \, p_s \, \rho_{\text{sky}} \cos(2\Delta\varphi), \\
U &= \frac{\rho_d}{\pi} \eta E_{\text{sky}} \rho_{\text{sky}} \sin(2\Delta\varphi)
    - \bar{R} \, \Lambda \, p_s \, \rho_{\text{sky}} \sin(2\Delta\varphi).
\end{aligned}
$$

При $\kappa_{\text{sky}} = 1$ компонента **$U$ не зависит от $k$** — это инвариант затенения.

## Результаты

| Метрика | Значение |
|---------|----------|
| **AUC** (кроны с просветами) | 0.92 – 0.98 |
| **AUC** (сплошные тени) | 0.71 – 0.82 |
| **TPR при FPR 5%** | до 0.80 (до 0.83 с пороговым переключателем) |
| **Контраст инварианта U** | 4.38 (измерение) vs 4.09 (диффузный расчёт) vs 4.87 (полный расчёт) |
| **RMSE k** | 0.07 – 0.13 |
| **Параметры модели** | ~0.37 млн |
| **GFLOPs** | ~4.1 |

<p align="center">
  <img src="images/dofp_raw16.jpg" alt="Результаты работы" width="600">
</p>

## Датасет

Состав датасета, описанный в статье:

| Компонент | Количество | Описание |
|-----------|------------|----------|
| Синтетические сцены | 12 000 | 70% кроны, 30% сплошные тени |
| Стендовые образцы | 6 | 4 материала |
| Кадры с БПЛА | 1 200 | Аэрофотосъёмка |
| Размеченные пары | 320 | Тень / низкое альбедо |

## Быстрый старт

### Установка

```bash
# Клонировать репозиторий
git clone https://github.com/ваш-путь/posid-net.git
cd posid-net

# Установить зависимости
pip install -r requirements.txt
```

### Обучение

```bash
python train.py \
    --epochs 100 \
    --batch-size 16 \
    --lr 1e-4 \
    --device cuda \
    --checkpoint-dir checkpoints
```

### Инференс

```bash
python inference.py \
    --checkpoint checkpoints/best_model.pth \
    --device cuda \
    --save-viz results/visualization.png
```

### Пример использования в коде

```python
import torch
from posid_net.model import PoSIDNet
from posid_net.losses import PoSIDLoss
from utils.dataset import create_dataloaders
from configs.config import cfg

# Создать модель
model = PoSIDNet().to('cuda')

# Функция потерь
criterion = PoSIDLoss()

# Даталоадеры
train_loader, val_loader, test_loader, labeled_loader = create_dataloaders(
    batch_size=16,
    num_workers=4
)

# Один шаг обучения
for batch in train_loader:
    S0 = batch['S0'].to('cuda')
    Q = batch['Q'].to('cuda')
    U = batch['U'].to('cuda')

    outputs = model(S0, Q, U)
    loss_dict = criterion(outputs, S0, Q, U)
    loss = loss_dict['loss']

    loss.backward()
    break

# Инференс
model.eval()
with torch.no_grad():
    outputs = model(S0, Q, U)
    rho_d = outputs['rho_d']      # альбедо
    k = outputs['k']              # теневой коэффициент
    U_inv = outputs['U_hat']      # инвариант затенения
    g = outputs['g']              # индекс применимости
```

## Структура проекта

```
posid-net/
├── configs/
│   ├── __init__.py
│   └── config.py          # Конфигурация: физика, архитектура, потери, обучение, данные
├── images/
│   ├── dofp_raw16.jpg     # Результаты работы модели 
│   └── posidnet_arch.pdf  # Архитектура модели
├── posid_net/
│   ├── __init__.py
│   ├── model.py           # Архитектура PoSID-NET (R, P, D, C компоненты)
│   └── losses.py          # Функции потерь (L_rec, L_art, L_par, L_mat, L_k, L_cal)
├── utils/
│   ├── __init__.py
│   ├── physics.py         # Прямая модель Стокса, Френель, небо Рэлея, спин-2 поворот
│   └── dataset.py         # Синтетический датасет, загрузчики данных
├── tests/
│   ├── __init__.py
│   └── test_model.py      # Тесты модели, инвариантности, датасета, потерь
├── train.py               # Скрипт обучения
├── inference.py           # Скрипт инференса и визуализации
├── requirements.txt       # Зависимости
└── README.md
```

## Технические детали

### Инвариант затенения

Компонента $U$ вектора Стокса в системе координат плоскости падения не содержит теневой коэффициент $k$ (при $\kappa_{\text{sky}} = 1$):

$$
U = \frac{\rho_d}{\pi} \, \eta \, E_{\text{sky}} \, \rho_{\text{sky}} \sin(2\Delta\varphi)
    - \bar{R} \, \Lambda \, p_s \, \rho_{\text{sky}} \sin(2\Delta\varphi).
$$

Это свойство сохраняется потому, что прямой солнечный свет неполяризован, и его диффузный отклик вносит вклад только в $Q$. Все слагаемые $U$ порождены небом, не перекрытым окcludером.

### Условие информативности

Инвариант информативен только при $\sin(2\Delta\varphi) \neq 0$. Вырождение происходит при:
- Солнце в плоскости ската ($\sin A = 0$)
- Солнце в зените ($\cos h = 0$)
- Дополнительной кривой вырождения: $\cos(2\alpha) \cos(h) \cos(A) = \sin(2\alpha) \sin(h)$

### Спин-2 эквивариантность

Пара $(Q, U)$ преобразуется как поле со спином 2 при повороте системы отсчёта, что используется в эквивариантных свёртках сети.

## Лицензия

Распространяется под лицензией MIT. См. файл [LICENSE](LICENSE) для подробностей.














  на неразмеченных данных | 

