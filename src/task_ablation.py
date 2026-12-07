"""task_ablation.py - Cok-gorevli ve tek-gorevli MLP karsilastirmasi.
Ayni MLP govdesi, ayni girdi, ayni ana split, ayni batch (256), ayni optimizer ve erken durdurma.
Tek-gorevli modelde egitim ve dogrulama kumeleri YALNIZ hedef j'si olculmus kayitlara indirgenir
(BatchNorm istatistikleri de yalniz bu kayitlardan gelir) ve kayipta yalniz j maskelenir; cikis
katmani yine 4 boyutludur, yalniz j egitilir. Test: ayni test kayitlari, yalniz hedef j. 5 seed.
Cikti: results/task_ablation_raw.csv, task_ablation_summary.csv
Calistir: python src/task_ablation.py
"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
import copy
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_loader import load_features, _split, MLPDataset, _mlp_collate
from model import MLP
from train import fit, predict, evaluate, fwd_mlp, DEVICE, DISPLAY, RESULTS
from feature_extraction import TARGET_NAMES

SEEDS = [0, 1, 2, 3, 4]

def loaders_for(dss, only=None):
    out = {}
    for sp, ds in dss.items():
        d = copy.copy(ds)
        if only is not None and sp in ('train', 'val'):
            sel = ds.M[:, only] > 0                       # yalniz hedef j'si olculmus kayitlar
            keep = np.zeros(len(TARGET_NAMES), dtype=np.float32); keep[only] = 1.0
            d.X, d.Y, d.M = ds.X[sel], ds.Y[sel], ds.M[sel] * keep
        out[sp] = DataLoader(d, batch_size=256, shuffle=(sp == 'train'), collate_fn=_mlp_collate,
                             drop_last=(sp == 'train' and len(d) % 256 == 1))   # BatchNorm korumasi
    return out

def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    samples, meta = load_features()
    dss = {sp: MLPDataset(_split(samples, sp), meta) for sp in ['train', 'val', 'test']}
    in_dim = dss['train'].X.shape[1]
    rows = []
    for seed in SEEDS:
        variants = [('multi-task', None)] + [(f'single-task', j) for j in range(len(TARGET_NAMES))]
        for name, j in variants:
            torch.manual_seed(seed); np.random.seed(seed)
            tag = name if j is None else f'{name}:{TARGET_NAMES[j]}'
            print(f'--- seed {seed} | {tag} ---')
            L = loaders_for(dss, j)
            m = fit(MLP(in_dim), L, fwd_mlp, tag)
            ps, ys, ms = predict(m, L['test'], fwd_mlp)
            tbl, _, _ = evaluate(ps, ys, ms, meta)
            for _, r in tbl.iterrows():
                if j is not None and r['target'] != TARGET_NAMES[j]:
                    continue
                rows.append({'seed': seed, 'variant': name, 'target': DISPLAY.get(r['target'], r['target']),
                             'R2': r['R2'], 'MAE': r['MAE'], 'RMSE': r['RMSE']})
    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RESULTS, 'task_ablation_raw.csv'), index=False)
    g = raw.groupby(['variant', 'target'])[['R2', 'MAE']].agg(['mean', 'std'])
    out = pd.DataFrame(index=g.index)
    for met in ['R2', 'MAE']:
        out[met] = [f'{a:.3f} ± {b:.3f}' for a, b in zip(g[(met, 'mean')], g[(met, 'std')])]
    out = out.reset_index()
    out.to_csv(os.path.join(RESULTS, 'task_ablation_summary.csv'), index=False)
    print(out.pivot(index='variant', columns='target', values='R2').to_string())
    # eslestirilmis fark (ayni seed): tek - cok
    piv = raw.pivot_table(index=['seed', 'target'], columns='variant', values='R2').reset_index()
    piv['diff'] = piv['single-task'] - piv['multi-task']
    print('\nR2 farki (tek - cok), seed ort ± s.s.:')
    print(piv.groupby('target')['diff'].agg(['mean', 'std']).round(3).to_string())

if __name__ == '__main__':
    main()
