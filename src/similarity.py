"""similarity.py - Yapisal benzerlik ve hata iliskisi.
Her test molekulunun egitim kumesine en yakin komsu Tanimoto benzerligi (Morgan r=2, 2048 bit;
modellerin kullandigi parmak izi) hesaplanir:
  (i)  ana split: test -> train,
  (ii) yayin holdout'u: 190 holdout molekulu -> egitim havuzu (Derin 2A/3A haric),
  (iii) Derin 2018'in 8 bileşigi -> (i) ve (ii)'nin egitim kumeleri.
(ii)'de molekul basina mutlak hata (5 seed ortalama tahmin, kayitlar uzerinden ortalama) ile
en yakin komsu benzerligi arasindaki Spearman korelasyonu ve benzerlik ucte-birliklerine gore MAE verilir.
Ayrica sekans modelleri icin 256 token kesme denetimi yapilir.
Cikti: results/similarity_molecules.csv, similarity_summary.csv, similarity_error.csv, token_audit.csv
Calistir: python src/similarity.py   (yalniz CPU; external_pool.py'den sonra)
"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

from data_utils import ROOT, SMILES_COL
from lopo import load_with_refs, select_publications, derin_keys
from data_loader import MAX_LEN

R = os.path.join(ROOT, 'results')
EXT_CSV = os.path.join(ROOT, 'data', 'external', 'derin2018.csv')
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def fp(smi):
    return GEN.GetFingerprint(Chem.MolFromSmiles(smi))

def nn_sim(query, ref):
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, ref)) for q in query])

def main():
    samples, meta, df = load_with_refs()
    key2smi = df.drop_duplicates('mol_key').set_index('mol_key')[SMILES_COL].to_dict()
    fps = {k: fp(s) for k, s in key2smi.items()}
    rows = []
    # (i) ana split
    sp = df.drop_duplicates('mol_key').set_index('mol_key')['split']
    trk = [k for k in sp.index if sp[k] == 'train']; tek = [k for k in sp.index if sp[k] == 'test']
    s_int = nn_sim([fps[k] for k in tek], [fps[k] for k in trk])
    rows += [{'set': 'internal test', 'mol_key': k, 'nn_tanimoto': v} for k, v in zip(tek, s_int)]
    # (ii) yayin holdout'u
    pubs = select_publications(df)
    ext = set(df.loc[df['Reference'].isin(pubs), 'mol_key'])
    derin_k = derin_keys()
    poolk = [k for k in key2smi if k not in ext and k not in derin_k]
    extk = sorted(ext)
    s_ext = nn_sim([fps[k] for k in extk], [fps[k] for k in poolk])
    rows += [{'set': 'publication holdout', 'mol_key': k, 'nn_tanimoto': v} for k, v in zip(extk, s_ext)]
    # (iii) Derin
    dd = pd.read_csv(EXT_CSV)
    dfp = [fp(s) for s in dd[SMILES_COL]]
    s_d1 = nn_sim(dfp, [fps[k] for k in trk])
    s_d2 = nn_sim(dfp, [fps[k] for k in poolk])
    rows += [{'set': 'Derin vs main-split train', 'mol_key': i, 'nn_tanimoto': v} for i, v in zip(dd['id'], s_d1)]
    rows += [{'set': 'Derin vs holdout training pool', 'mol_key': i, 'nn_tanimoto': v} for i, v in zip(dd['id'], s_d2)]
    mol = pd.DataFrame(rows)
    mol.to_csv(os.path.join(R, 'similarity_molecules.csv'), index=False)
    summ = mol.groupby('set')['nn_tanimoto'].describe(percentiles=[.25, .5, .75]).round(3)
    summ.to_csv(os.path.join(R, 'similarity_summary.csv'))
    print(summ.to_string())

    # hata - benzerlik (yayin holdout'u)
    pr = pd.read_csv(os.path.join(R, 'extpool_noleak_predictions.csv'))
    pr = pr[pr.set == 'pooled_external'].copy()
    k_of = {s: Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in pr['id'].unique()}
    pr['mol_key'] = pr['id'].map(k_of)
    ens = pr.groupby(['model', 'target', 'mol_key', 'solvent', 'measured'], as_index=False)['predicted'].mean()
    ens['abs_err'] = (ens['predicted'] - ens['measured']).abs()
    per_mol = ens.groupby(['model', 'target', 'mol_key'], as_index=False)['abs_err'].mean()
    simmap = dict(zip(extk, s_ext))
    per_mol['nn_tanimoto'] = per_mol['mol_key'].map(simmap)
    tert = np.nanpercentile(s_ext, [100 / 3, 200 / 3])
    per_mol['sim_tertile'] = np.digitize(per_mol['nn_tanimoto'], tert)
    out = []
    for (mdl, tg), gg in per_mol.groupby(['model', 'target']):
        r = spearmanr(gg['nn_tanimoto'], gg['abs_err'])
        rec = {'model': mdl, 'target': tg, 'n_mol': len(gg), 'spearman_sim_vs_err': round(float(r.statistic), 3),
               'p_value': float(r.pvalue)}
        for t, lab in enumerate(['low', 'mid', 'high']):
            rec[f'MAE_{lab}_sim'] = round(float(gg.loc[gg.sim_tertile == t, 'abs_err'].mean()), 4)
        out.append(rec)
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(R, 'similarity_error.csv'), index=False)
    print('\nUcte-bir sinirlari (Tanimoto):', np.round(tert, 3))
    print(out.to_string(index=False))

    # sekans uzunlugu denetimi
    L = np.array([len(s['token_ids']) for s in samples])
    aud = pd.DataFrame([{'n_records': len(L), 'max_len': int(L.max()), 'p99': float(np.percentile(L, 99)),
                         'n_truncated_at_256': int((L > MAX_LEN).sum())}])
    aud.to_csv(os.path.join(R, 'token_audit.csv'), index=False)
    print('\nToken denetimi:', aud.to_dict('records')[0])

if __name__ == '__main__':
    main()
