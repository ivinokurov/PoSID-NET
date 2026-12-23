"""
Сравнительный анализ PoSID-NET
Сравнивает AUC, TPR@FPR5, Contrast U, RMSE k.
"""

import os, sys, json, argparse
import torch, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import cfg
from posid_net.model import PoSIDNet
from posid_net.losses import PoSIDLoss
from utils.dataset import create_dataloaders


def auc_score(labels, scores):
    labels, scores = np.array(labels), np.array(scores)
    if len(np.unique(labels)) < 2: return 0.5
    idx = np.argsort(scores)[::-1]
    s = labels[idx]
    p = np.sum(labels)
    n = len(labels) - p
    if p == 0 or n == 0: return 0.5
    c = sum(i for i, l in enumerate(s) if l == 1)
    return c / (p * n)


def evaluate(mdl, dl, dev):
    mdl.eval()
    m = {'auc': 0.0, 'tpr_fpr5': 0.0, 'contrast_u': 0.0, 'rmse_k': 0.0, 'n': 0}
    L, S, Kt, Kp = [], [], [], []
    with torch.no_grad():
        for b in dl:
            s0 = b['S0'].to(dev)
            q = b['Q'].to(dev)
            u = b['U'].to(dev)
            out = mdl(s0, q, u)
            u_inv = out['U_hat']
            if 'is_crown' in b:
                L.extend((b['is_crown'].cpu().numpy() > 0.5).tolist())
                S.extend(out['g'].cpu().numpy().flatten().tolist())
                Kt.extend(b['k_scalar'].cpu().numpy().tolist())
                Kp.extend(out['k'].cpu().numpy().flatten().tolist())
            m['n'] += s0.shape[0]

    if L and S:
        m['auc'] = auc_score(L, S)
        # TPR@FPR5%
        idx = np.argsort(S)[::-1]
        sl, SL = np.array(L)[idx], np.array(L)
        fp_5 = max(1, int(0.05 * (len(L) - sum(L))))
        fp, tpr = 0, 0.0
        for i, (l, sc) in enumerate(zip(sl, S[idx])):
            if fp >= fp_5:
                tpr = np.sum(L[:i]) / p if (p := sum(L)) > 0 else 0
                break
            if l == 0: fp += 1
        m['tpr_fpr5'] = tpr

    if len(u_inv) > 100:
        uv = np.array([float(v) for v in u_inv])
        uv = uv[~np.isnan(uv)]; uv = uv[~np.isinf(uv)]; uv = uv[uv > 1e-10]
        m['contrast_u'] = float(np.max(uv) / np.min(uv)) if len(uv) > 1 else 1.0

    if Kt and Kp:
        m['rmse_k'] = float(np.sqrt(np.mean((np.array(Kt) - np.array(Kp)) ** 2)))

    m['n'] = int(m['n'])
    return m


def run(mdl_path, dev='cuda', scen=1200, pair=100):
    dev = torch.device(dev if torch.cuda.is_available() else 'cpu')
    mdl = PoSIDNet().to(dev)
    ck = torch.load(mdl_path, map_location=dev)
    mdl.load_state_dict(ck['model_state_dict']); mdl.eval()
    _, _, _, ld = create_dataloaders(batch_size=16, synthetic_scenes=scen, labeled_pairs=pair)
    c = PoSIDLoss(); m = evaluate(mdl, ld, c, dev)
    print(f"AUC: {m['auc']:.4f}  TPR@FPR5%: {m['tpr_fpr5']:.4f}  Contrast U: {m['contrast_u']:.2f}  RMSE k: {m['rmse_k']:.4f}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dev', default='cuda')
    ap.add_argument('--scen', type=int, default=1200)
    ap.add_argument('--pair', type=int, default=100)
    ap.add_argument('--out', default='res.json')
    a = ap.parse_args()
    print(f'Анализ: {a.model}')
    m = run(a.model, a.dev, a.scen, a.pair)
    with open(a.out, 'w') as f: json.dump(m, f, indent=2)
    print(f'Сохранено: {a.out}')


if __name__ == '__main__':
    main()