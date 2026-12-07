"""bootstrap_ci.py - Molekul-kume bootstrap ile %95 guven araliklari.
Seed s.s. yalniz egitim stokastikligini gosterir; ayni molekulun farkli cozucu kayitlari bagimsiz
degildir. Burada her bootstrap orneginde TEST MOLEKULLERI (InChIKey) yerine koyarak cekilir,
secilen molekullerin tum kayitlari alinir, metrik her seed icin hesaplanip seedler uzerinden
ortalanir. Boylece GA, 'seed ortalamasi metrigin' test-molekulu orneklemesine duyarliligini verir.
Ayrica: MLP ile her modelin eslestirilmis farki (ayni bootstrap ornekleri), yayin holdout'u icin
yayin-bazli makro sonuclar (12 yayinin medyan / IQR'si).
Girdi : results/multiseed_internal_predictions.csv, baselines_predictions.csv,
        extpool_noleak_predictions.csv
Cikti : results/bootstrap_ci.csv, bootstrap_paired_vs_MLP.csv, publication_macro.csv
Calistir: python src/bootstrap_ci.py   (yalniz CPU, birkac dakika)
"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results')
B = 2000
RNG = np.random.default_rng(12345)
DISP = {'lambda_abs': 'Abs. λmax (nm)', 'lambda_em': 'Em. λmax (nm)', 'QY': 'ΦF (quantum yield)',
        'log_eps': 'log ε'}
_key_cache = {}

def key(smi):
    if smi not in _key_cache:
        m = Chem.MolFromSmiles(smi)
        _key_cache[smi] = Chem.MolToInchiKey(m) if m is not None else smi
    return _key_cache[smi]

def r2(y, p):
    st = np.sum((y - y.mean()) ** 2)
    return 1 - np.sum((y - p) ** 2) / st if st > 1e-12 else np.nan

def rho(y, p):
    if len(y) < 3:
        return np.nan
    a, b = rankdata(y), rankdata(p)
    a -= a.mean(); b -= b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan

METRICS = {'MAE': lambda y, p: float(np.mean(np.abs(y - p))), 'R2': r2, 'rho': rho}

def load_all():
    frames = []
    ms = pd.read_csv(os.path.join(R, 'multiseed_internal_predictions.csv'))
    ms['set'] = 'internal'; frames.append(ms)
    bl = pd.read_csv(os.path.join(R, 'baselines_predictions.csv'))
    bl['set'] = bl['split'].map({'internal': 'internal', 'pooled_external': 'pooled_external'})
    bl['target'] = bl['target'].map(DISP)
    frames.append(bl)
    ep = pd.read_csv(os.path.join(R, 'extpool_noleak_predictions.csv'))
    ep = ep.rename(columns={'id': 'chromophore'})
    frames.append(ep)
    cols = ['set', 'model', 'seed', 'target', 'chromophore', 'solvent', 'measured', 'predicted', 'publication']
    df = pd.concat([f.reindex(columns=cols) for f in frames], ignore_index=True)
    df['cluster'] = [c if s == 'derin2018' else key(c) for s, c in zip(df['set'], df['chromophore'])]
    return df

def main():
    df = load_all()
    rows, paired = [], []
    for (st, tg), g in df.groupby(['set', 'target']):
        # ayni bootstrap cekilisleri tum modeller icin (eslestirilmis fark): cluster listesi ortak olmali
        clusters = np.array(sorted(g['cluster'].unique()))
        draws = RNG.integers(0, len(clusters), size=(B, len(clusters)))
        res = {}
        for mdl, sub in g.groupby('model'):
            # eslestirilmis fark icin tum modeller ayni test molekullerini kapsamali
            assert set(sub['cluster'].unique()) == set(clusters), (st, tg, mdl, 'kume kumesi farkli')
            seeds = sorted(sub['seed'].unique())
            idx = {s: sub[sub.seed == s].groupby('cluster').indices for s in seeds}
            y = {s: sub[sub.seed == s]['measured'].values for s in seeds}
            p = {s: sub[sub.seed == s]['predicted'].values for s in seeds}
            point = {m: np.nanmean([f(y[s], p[s]) for s in seeds]) for m, f in METRICS.items()}
            dist = {m: np.empty(B) for m in METRICS}
            for b in range(B):
                cl = clusters[draws[b]]
                vals = {m: [] for m in METRICS}
                for s in seeds:
                    parts = [idx[s][c] for c in cl if c in idx[s]]
                    if not parts:
                        continue
                    ii = np.concatenate(parts)
                    for m, f in METRICS.items():
                        vals[m].append(f(y[s][ii], p[s][ii]))
                for m in METRICS:
                    dist[m][b] = np.nanmean(vals[m]) if vals[m] else np.nan
            res[mdl] = {}
            for m in METRICS:
                lo, hi = np.nanpercentile(dist[m], [2.5, 97.5])
                res[mdl][m] = (point[m], dist[m])
                rows.append({'set': st, 'target': tg, 'model': mdl, 'metric': m,
                             'n_molecules': len(clusters), 'estimate': round(point[m], 4),
                             'ci_low': round(lo, 4), 'ci_high': round(hi, 4)})
        if 'MLP' in res:
            for mdl in res:
                if mdl == 'MLP':
                    continue
                for mname in METRICS:
                    d = res[mdl][mname][1] - res['MLP'][mname][1]
                    lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    paired.append({'set': st, 'target': tg, 'model': mdl, 'metric': mname,
                                   'diff_vs_MLP': round(res[mdl][mname][0] - res['MLP'][mname][0], 4),
                                   'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
                                   'ci_excludes_0': bool(lo > 0 or hi < 0)})
        print(f'  {st} | {tg} tamam', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(R, 'bootstrap_ci.csv'), index=False)
    pd.DataFrame(paired).to_csv(os.path.join(R, 'bootstrap_paired_vs_MLP.csv'), index=False)

    # yayin-bazli makro sonuclar (yalniz 12 secili yayinin kendi kayitlari)
    pe = df[df.set == 'pooled_external']
    perpub = pd.read_csv(os.path.join(R, 'extpool_noleak_perpub.csv'))
    pubs = sorted(perpub['publication'].unique())
    mrows = []
    for (mdl, tg), g in pe[pe.publication.isin(pubs)].groupby(['model', 'target']):
        vals = {m: [] for m in ['MAE', 'rho']}
        for pub, gp in g.groupby('publication'):
            per_seed = [(METRICS['MAE'](gs.measured.values, gs.predicted.values),
                         METRICS['rho'](gs.measured.values, gs.predicted.values)) for _, gs in gp.groupby('seed')]
            vals['MAE'].append(np.nanmean([a for a, _ in per_seed]))
            vals['rho'].append(np.nanmean([b for _, b in per_seed]))
        for m, v in vals.items():
            v = np.array(v, dtype=float)
            mrows.append({'model': mdl, 'target': tg, 'metric': m, 'n_pub': int(np.isfinite(v).sum()),
                          'macro_mean': round(np.nanmean(v), 4), 'median': round(np.nanmedian(v), 4),
                          'q25': round(np.nanpercentile(v, 25), 4), 'q75': round(np.nanpercentile(v, 75), 4)})
    pd.DataFrame(mrows).to_csv(os.path.join(R, 'publication_macro.csv'), index=False)

    out = pd.DataFrame(rows)
    show = out[(out.metric.isin(['R2', 'MAE'])) & (out.target.isin(['Abs. λmax (nm)', 'ΦF (quantum yield)']))]
    print(show.to_string(index=False))

if __name__ == '__main__':
    main()
