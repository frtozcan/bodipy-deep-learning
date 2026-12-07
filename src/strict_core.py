"""strict_core.py - Klasik BODIPY cekirdegi duyarlilik analizi.
607 SMILES'in 550'si klasik 4,4-difloro-4-bora-3a,4a-diaza-s-indasen iskeletini tasir (strict_core);
57'si yakin akrabadir. Ana split korunur, train/val/test YALNIZ strict-core molekullerine indirgenir,
standartlastirma bu egitim kumesinden yeniden hesaplanir; MLP (5 seed) ve XGBoost (5 seed) yeniden
egitilir. Karsilastirma icin tum veriyle egitilmis modellerin AYNI strict-core test kayitlarindaki
basarimi da (multiseed_internal_predictions.csv, baselines_predictions.csv) raporlanir.
Cikti: results/strict_core_raw.csv, strict_core_summary.csv
Calistir: python src/strict_core.py   (multiseed.py ve baselines.py'den SONRA)
"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import torch

from data_utils import ROOT
from model import MLP
from train import fit, predict, evaluate, fwd_mlp, DISPLAY, RESULTS
from lopo import load_with_refs, fold_meta, build_loaders
from data_loader import MLPDataset
from feature_extraction import TARGET_NAMES

SEEDS = [0, 1, 2, 3, 4]

def metr(yt, yp):
    st = np.sum((yt - yt.mean()) ** 2)
    return {'R2': float(1 - np.sum((yt - yp) ** 2) / st), 'MAE': float(np.mean(np.abs(yt - yp)))}

def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    samples, base_meta, df = load_with_refs()
    sc = dict(zip(df['Chromophore'], df['strict_core'].astype(bool)))
    keep = [s for s in samples if sc[s['chromophore']]]
    tr = [s for s in keep if s['split'] == 'train']
    va = [s for s in keep if s['split'] == 'val']
    te = [s for s in keep if s['split'] == 'test']
    print(f"strict-core: train {len(tr)} / val {len(va)} / test {len(te)} kayit | "
          f"{len({s['mol_key'] for s in keep})} molekul")
    meta = fold_meta(base_meta, tr)
    L = build_loaders(tr, va, te, meta)
    rows = []
    from xgboost import XGBRegressor
    Xtr, Xte = MLPDataset(tr, meta).X, MLPDataset(te, meta).X
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        m = fit(MLP(L['in_dim']), L['mlp'], fwd_mlp, 'MLP-strict')
        ps, ys, ms = predict(m, L['mlp']['test'], fwd_mlp)
        tbl, _, _ = evaluate(ps, ys, ms, meta)
        for _, r in tbl.iterrows():
            rows.append({'trained_on': 'strict-core only', 'model': 'MLP', 'seed': seed,
                         'target': DISPLAY.get(r['target'], r['target']), 'R2': r['R2'], 'MAE': r['MAE']})
        for j, t in enumerate(TARGET_NAMES):
            ytr = np.array([s['targets'][j] for s in tr]); otr = np.array([s['mask'][j] > 0 for s in tr])
            yte = np.array([s['targets'][j] for s in te]); ote = np.array([s['mask'][j] > 0 for s in te])
            mdl = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8,
                               colsample_bytree=0.5, tree_method='hist', random_state=seed)
            yp = mdl.fit(Xtr[otr], ytr[otr]).predict(Xte[ote])
            rows.append({'trained_on': 'strict-core only', 'model': 'XGBoost', 'seed': seed,
                         'target': DISPLAY.get(t, t), **metr(yte[ote], yp)})
        print(f'  seed {seed} tamam', flush=True)

    # karsilastirma: tum veriyle egitilmis modeller, ayni strict-core test kayitlari
    te_keys = {(s['chromophore'], s['solvent']) for s in te}
    ms = pd.read_csv(os.path.join(RESULTS, 'multiseed_internal_predictions.csv'))
    bl = pd.read_csv(os.path.join(RESULTS, 'baselines_predictions.csv'))
    bl = bl[bl.split == 'internal'].copy(); bl['target'] = bl['target'].map(DISPLAY)
    for src, mdl in [(ms, 'MLP'), (bl, 'XGBoost')]:
        d = src[(src.model == mdl)]
        d = d[[(c, v) in te_keys for c, v in zip(d.chromophore, d.solvent)]]
        for (seed, tg), g in d.groupby(['seed', 'target']):
            rows.append({'trained_on': 'all BODIPY data', 'model': mdl, 'seed': seed, 'target': tg,
                         **metr(g.measured.values, g.predicted.values)})
    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RESULTS, 'strict_core_raw.csv'), index=False)
    g = raw.groupby(['trained_on', 'model', 'target'])[['R2', 'MAE']].agg(['mean', 'std'])
    out = pd.DataFrame(index=g.index)
    for met in ['R2', 'MAE']:
        out[met] = [f'{a:.3f} ± {b:.3f}' for a, b in zip(g[(met, 'mean')], g[(met, 'std')])]
    out = out.reset_index(); out.to_csv(os.path.join(RESULTS, 'strict_core_summary.csv'), index=False)
    print(out.to_string(index=False))

if __name__ == '__main__':
    main()
