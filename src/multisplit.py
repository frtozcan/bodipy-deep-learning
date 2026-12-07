"""multisplit.py - Farkli kromofor bolmeleriyle tekrar (sonuclar tek bolmeye mi bagli?).
5 bolme tohumu (0-4); her birinde 70/15/15 kromofor bazli bolme. Hedef ve tanimlayici
standartlastirmasi her bolmenin egitim kismindan yeniden hesaplanir (lopo.fold_meta).
Her bolmede 4 sinir agi (egitim tohumu 0) ve, sklearn + xgboost kuruluysa, RF ve XGBoost
(baselines.py ile ayni ayarlar, ayni MLP girdisi).
NOT: sekans modellerinin token sozlugu ozgun (seed 42) egitim kumesinden gelir; yeni bolmelerde
yalniz o kumede hic gecmeyen nadir tokenlar [UNK] olur.
Cikti: results/multisplit_raw.csv, multisplit_summary.csv, multisplit_ranks.csv
Calistir: python src/multisplit.py   (GPU; RF/XGBoost kismi CPU)
"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import torch

from model import MLP, CNN1D, SMILESTransformer, GATv2Net
from train import fit, predict, evaluate, fwd_mlp, fwd_seq, fwd_graph, DEVICE, DISPLAY, RESULTS
from lopo import load_with_refs, fold_meta, build_loaders
from data_loader import MLPDataset
from feature_extraction import TARGET_NAMES

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TRAIN_SEED = 0

def make_split(samples, ss):
    mols = sorted({s['mol_key'] for s in samples})
    rng = np.random.default_rng(ss); rng.shuffle(mols)
    n = len(mols); ntr, nva = int(0.70 * n), int(0.15 * n)
    trm, vam = set(mols[:ntr]), set(mols[ntr:ntr + nva])
    tr = [s for s in samples if s['mol_key'] in trm]
    va = [s for s in samples if s['mol_key'] in vam]
    te = [s for s in samples if s['mol_key'] not in trm and s['mol_key'] not in vam]
    return tr, va, te

def tree_rows(tr, te, meta, ss):
    try:
        from sklearn.ensemble import RandomForestRegressor
        from xgboost import XGBRegressor
    except ImportError:
        print('RF/XGBoost atlandi (sklearn veya xgboost kurulu degil)')
        return []
    Xtr, Xte = MLPDataset(tr, meta).X, MLPDataset(te, meta).X
    Ytr = np.stack([s['targets'] for s in tr]).astype(float)
    Yte = np.stack([s['targets'] for s in te]).astype(float)
    makers = [
        ('RF', lambda: RandomForestRegressor(n_estimators=500, max_features=0.3, n_jobs=-1,
                                             random_state=TRAIN_SEED)),
        ('XGBoost', lambda: XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=6,
                                         subsample=0.8, colsample_bytree=0.5, tree_method='hist',
                                         random_state=TRAIN_SEED)),
    ]
    out = []
    for name, mk in makers:
        for j, t in enumerate(TARGET_NAMES):
            a, b = ~np.isnan(Ytr[:, j]), ~np.isnan(Yte[:, j])
            yp = mk().fit(Xtr[a], Ytr[a, j]).predict(Xte[b])
            if t == 'QY':
                yp = np.clip(yp, 0, 1)
            yt = Yte[b, j]
            out.append({'split_seed': ss, 'model': name, 'target': DISPLAY.get(t, t), 'n': int(b.sum()),
                        'R2': round(float(1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)), 4),
                        'RMSE': round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
                        'MAE': round(float(np.mean(np.abs(yt - yp))), 4)})
        print(f'  {name} tamam')
    return out

def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    samples, base_meta, _ = load_with_refs()
    rows = []
    for ss in SPLIT_SEEDS:
        tr, va, te = make_split(samples, ss)
        meta = fold_meta(base_meta, tr)
        L = build_loaders(tr, va, te, meta)
        print(f"\n=== bolme {ss}: train {len(tr)} / val {len(va)} / test {len(te)} kayit | {DEVICE} ===")
        cfg = [('MLP', 'mlp', fwd_mlp, lambda: MLP(L['in_dim'])),
               ('1D-CNN', 'seq', fwd_seq, lambda: CNN1D(meta['vocab_size'])),
               ('Transformer', 'seq', fwd_seq, lambda: SMILESTransformer(meta['vocab_size'])),
               ('GATv2', 'graph', fwd_graph, lambda: GATv2Net())]
        for name, key, fwd, build in cfg:
            torch.manual_seed(TRAIN_SEED); np.random.seed(TRAIN_SEED)
            print(f'--- bolme {ss} | {name} ---')
            m = fit(build(), L[key], fwd, name)
            ps, ys, ms = predict(m, L[key]['test'], fwd)
            tbl, _, _ = evaluate(ps, ys, ms, meta)
            for _, r in tbl.iterrows():
                rows.append({'split_seed': ss, 'model': name,
                             'target': DISPLAY.get(r['target'], r['target']), 'n': int(r['n']),
                             'R2': r['R2'], 'RMSE': r['RMSE'], 'MAE': r['MAE']})
        rows += tree_rows(tr, te, meta, ss)
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS, 'multisplit_raw.csv'), index=False)  # ara kayit
    return pd.DataFrame(rows)

if __name__ == '__main__':
    raw = main()
    raw.to_csv(os.path.join(RESULTS, 'multisplit_raw.csv'), index=False)
    g = raw.groupby(['model', 'target'])[['R2', 'MAE']].agg(['mean', 'std'])
    out = pd.DataFrame(index=g.index)
    for met in ['R2', 'MAE']:
        out[met] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(g[(met, 'mean')], g[(met, 'std')])]
    out = out.reset_index()
    out.to_csv(os.path.join(RESULTS, 'multisplit_summary.csv'), index=False)

    raw['rank'] = raw.groupby(['split_seed', 'target'])['R2'].rank(ascending=False)
    rk = raw.groupby(['model', 'target'])['rank'].agg(['mean', 'min', 'max']).round(2).reset_index()
    first = raw[raw['rank'] == 1].groupby(['target', 'model']).size().rename('n_first').reset_index()
    rk = rk.merge(first, on=['model', 'target'], how='left').fillna({'n_first': 0})
    rk.to_csv(os.path.join(RESULTS, 'multisplit_ranks.csv'), index=False)

    print('\n=== R2 (5 bolme ort ± s.s.) ===')
    print(out.pivot(index='model', columns='target', values='R2').to_string())
    print('\n=== Ortalama R2 sirasi (1 = en iyi) ===')
    print(rk.pivot(index='model', columns='target', values='mean').to_string())
    print('\n=== Kac bolmede birinci ===')
    print(rk.pivot(index='model', columns='target', values='n_first').to_string())
