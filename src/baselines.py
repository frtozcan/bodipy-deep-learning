"""baselines.py - Klasik ML karsilastirmasi (Random Forest, XGBoost).
Girdi, MLP ile ayni: Morgan (r=2, 2048 bit) + 10 kromofor tanimlayicisi + 10 cozucu tanimlayicisi.
Her hedef icin ayri model (agaclar maskeli cok-gorevli kaybi desteklemez).
Iki duzey: (i) ic test (bodipy.csv 'split'), (ii) havuzlanmis harici (12 yayin, external_pool.py ile ayni secim).
ΦF tahminleri KIRPILMAZ (sinir aglariyla ayni: ham tahmin); yayin holdout'unda Derin 2018
bilesikleri (2A, 3A) egitim havuzundan cikarilir ve dogrulama molekulleri external_pool.py ile
birebir ayni secilir (ayni siralama + ayni rng) -> agaclar ve sinir aglari ayni egitim kumesini gorur.
Nokta bazinda tahminler results/baselines_predictions.csv'ye yazilir (bootstrap GA icin).
Kullanim: python src/baselines.py                 (varsayilan: data/processed/bodipy.csv -> results/)
          python src/baselines.py --jobs=4        (GPU isiyle ayni anda calisacaksa cekirdek sayisini sinirla)
          python src/baselines.py <bodipy.csv> <cikti_klasoru>
"""
import sys, os
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, DataStructs
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
RDLogger.DisableLog('rdApp.*')

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_args = [a for a in sys.argv[1:] if not a.startswith('--')]
CSV = _args[0] if len(_args) > 0 else os.path.join(_ROOT, 'data', 'processed', 'bodipy.csv')
OUT = _args[1] if len(_args) > 1 else os.path.join(_ROOT, 'results')
JOBS = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--jobs=')), -1))
os.makedirs(OUT, exist_ok=True)
S, SOLV = 'Chromophore', 'Solvent'
TARGETS = ['lambda_abs', 'lambda_em', 'QY', 'log_eps']
SEEDS = [0, 1, 2, 3, 4]
MIN_MOL, MIN_QY, N_FOLDS, EXCLUDE = 5, 5, 12, {'10.1039/c4cs00030g'}
DESC = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA, Descriptors.NumHAcceptors,
        Descriptors.NumHDonors, Descriptors.NumRotatableBonds, Descriptors.NumAromaticRings,
        Descriptors.FractionCSP3, Descriptors.RingCount, Descriptors.NumHeteroatoms]

def morgan(smi):
    bv = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
    a = np.zeros(2048, dtype=np.float32); DataStructs.ConvertToNumpyArray(bv, a); return a

def desc(smi):
    m = Chem.MolFromSmiles(smi)
    return np.array([float(f(m)) for f in DESC], dtype=np.float32)

df = pd.read_csv(CSV)
# Molekul kimligi = InChIKey (ayni molekulun farkli SMILES yazimlarini birlestirir)
_KEY = {s: Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in df[S].unique()}
df['mol_key'] = df[S].map(_KEY)
cache_c = {s: np.concatenate([morgan(s), desc(s)]) for s in df[S].unique()}
cache_s = {s: desc(s) for s in df[SOLV].unique()}
X = np.stack([np.concatenate([cache_c[c], cache_s[v]]) for c, v in zip(df[S], df[SOLV])])
Y = df[TARGETS].values.astype(float)

def make(name, seed):
    if name == 'RF':
        return RandomForestRegressor(n_estimators=500, max_features=0.3, min_samples_leaf=1,
                                     n_jobs=JOBS, random_state=seed)
    return XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8,
                        colsample_bytree=0.5, tree_method='hist', n_jobs=(JOBS if JOBS > 0 else os.cpu_count()), random_state=seed)

def score(yt, yp):
    ss_res, ss_tot = np.sum((yt - yp) ** 2), np.sum((yt - yt.mean()) ** 2)
    return dict(MAE=float(np.mean(np.abs(yt - yp))), R2=float(1 - ss_res / ss_tot),
                rho=float(spearmanr(yt, yp).statistic))

# havuzlanmis harici secimi (external_pool.py ile ayni)
# lopo.select_publications ile ayni kural (InChIKey sayisi; esitlikte kayit sayisi, sonra DOI)
g = (df.groupby('Reference').agg(mol=('mol_key', 'nunique'), qy=('QY', 'count'), rec=('mol_key', 'size'))
       .reset_index().sort_values(['mol', 'rec', 'Reference'], ascending=[False, False, True]))
pubs = [r.Reference for r in g.itertuples()
        if r.mol >= MIN_MOL and r.qy >= MIN_QY and r.Reference not in EXCLUDE][:N_FOLDS]
print('Holdout yayinlari:', pubs, flush=True)
ext_mols = set(df.loc[df['Reference'].isin(pubs), 'mol_key'])
is_ext = df['mol_key'].isin(ext_mols).values
# Derin 2018 bilesikleri yayin holdout'unun egitim havuzuna girmez (external_pool.py --exclude-derin ile ayni)
_DERIN = os.path.join(_ROOT, 'data', 'external', 'derin2018.csv')
derin_k = {Chem.MolToInchiKey(Chem.MolFromSmiles(x)) for x in pd.read_csv(_DERIN)[S]}
is_derin = df['mol_key'].isin(derin_k).values
print('Havuzdan cikarilan Derin molekulu:', len(set(df.loc[is_derin & ~is_ext, 'mol_key'])),
      '| kayit:', int((is_derin & ~is_ext).sum()), flush=True)

rows, prows = [], []
pool_ok = (~is_ext) & (~is_derin)
for seed in SEEDS:
    splits = {'internal': (df['split'].eq('train').values, df['split'].eq('test').values)}
    rng = np.random.default_rng(seed)
    pool_mols = sorted(set(df.loc[pool_ok, 'mol_key'])); rng.shuffle(pool_mols)
    val = set(pool_mols[:max(int(0.12 * len(pool_mols)), 1)])
    splits['pooled_external'] = (pool_ok & ~df['mol_key'].isin(val).values, is_ext)
    for split, (tr, te) in splits.items():
        for j, t in enumerate(TARGETS):
            mtr, mte = tr & ~np.isnan(Y[:, j]), te & ~np.isnan(Y[:, j])
            for name in ['RF', 'XGBoost']:
                mdl = make(name, seed).fit(X[mtr], Y[mtr, j])
                yp = mdl.predict(X[mte])                 # kirpma yok
                rows.append(dict(split=split, model=name, seed=seed, target=t,
                                 n=int(mte.sum()), **score(Y[mte, j], yp)))
                idx = np.where(mte)[0]
                prows += [dict(split=split, model=name, seed=seed, target=t,
                               chromophore=df[S].iloc[k], solvent=df[SOLV].iloc[k],
                               publication=df['Reference'].iloc[k],
                               measured=float(Y[k, j]), predicted=float(p))
                          for k, p in zip(idx, yp)]
        print('seed', seed, split, 'tamam', flush=True)

pd.DataFrame(prows).to_csv(os.path.join(OUT, 'baselines_predictions.csv'), index=False)
raw = pd.DataFrame(rows)
raw.to_csv(os.path.join(OUT, 'baselines_raw.csv'), index=False)
agg = raw.groupby(['split', 'model', 'target'])[['MAE', 'R2', 'rho']].agg(['mean', 'std'])
out = pd.DataFrame(index=agg.index)
for m in ['MAE', 'R2', 'rho']:
    out[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(agg[(m, 'mean')], agg[(m, 'std')])]
out = out.reset_index(); out.to_csv(os.path.join(OUT, 'baselines_summary.csv'), index=False)
print(out.to_string(index=False))
