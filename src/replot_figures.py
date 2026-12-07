"""replot_figures.py - Makale sekillerini kayitli sonuc dosyalarindan 300 dpi yeniden cizer.
Egitim veya model gerekmez; yalnizca results/*.csv ve data/processed/bodipy.csv okunur.
Sekil boyutlari (figsize) orijinallerle ayni tutulur, boylece Word'deki yerlesim bozulmaz;
yazi boyutlari buyutulmustur.
Model tahmini gerektiren Sekil 2 (extpool_parity.png) burada YOK: external_pool.py ile uretilir.
Kullanim: python src/replot_figures.py [cikti_klasoru]   (varsayilan: results/fig300)
"""
import os, sys, io
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'fig300')
os.makedirs(OUT, exist_ok=True)
DPI = 300
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 12, 'axes.labelsize': 12,
                     'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 10,
                     'figure.titlesize': 13})
TARGETS = ['Abs. λmax (nm)', 'Em. λmax (nm)', 'ΦF (quantum yield)', 'log ε']

def save(fig, name):
    fig.tight_layout(); p = os.path.join(OUT, name); fig.savefig(p, dpi=DPI); plt.close(fig); print(p)

# Sekil 1 - mimari karsilastirmasi (ic test R2)
d = pd.read_csv(os.path.join(R, 'multiseed_internal_raw.csv'))
g = d.groupby(['model', 'target'])['R2'].agg(['mean', 'std'])
mu, sd = g['mean'].unstack()[TARGETS], g['std'].unstack()[TARGETS]
fig, ax = plt.subplots(figsize=(9.5, 5)); x = np.arange(4); w = 0.2
for i, m in enumerate(mu.index):
    ax.bar(x + i * w, mu.loc[m], w, yerr=sd.loc[m], capsize=3, label=m)
ax.set_xticks(x + 1.5 * w); ax.set_xticklabels(TARGETS); ax.set_ylim(0, 1)
ax.set_ylabel('Test R² (mean ± s.d., 5 seeds)'); ax.legend()
ax.set_title('Architecture comparison — internal test (BODIPY)')
save(fig, 'multiseed_R2.png')

# Sekil 3a / 3b - substituent probu
p = pd.read_csv(os.path.join(R, 'probe_predictions.csv'))
CLS = {'alkyl': '#2ca02c', 'EDG': '#1f77b4', 'neutral': '#7f7f7f', 'halogen': '#ff7f0e', 'EWG': '#d62728'}
models = [m for m in ['MLP', '1D-CNN', 'Transformer', 'GATv2', 'RF', 'XGBoost'] if f'{m}_QY' in p.columns]
sub = p[p.r35 == 'Me'].reset_index(drop=True)
fig, axes = plt.subplots(len(models), 1, figsize=(11, 3.0 * len(models)), sharex=True)
for ax, m in zip(axes, models):
    ax.bar(np.arange(len(sub)), sub[f'{m}_QY'], yerr=sub[f'{m}_QY_sd'], capsize=3,
           color=[CLS[c] for c in sub.meso_class])
    ax.set_ylabel('Predicted ΦF'); ax.set_title(f'{m} (mean ± s.d., 5 seeds)')
axes[-1].set_xticks(np.arange(len(sub))); axes[-1].set_xticklabels(sub.label, rotation=35, ha='right')
axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=v) for v in CLS.values()], list(CLS), ncol=5, fontsize=10)
fig.suptitle('In-silico meso-substituent probe — predicted ΦF (3,5-dimethyl BODIPY, CHCl₃)')
save(fig, 'probe_QY.png')

fig, ax = plt.subplots(figsize=(7.5, 5))
for m in models:
    rows = [sub[sub.label == f'4-{h}-phenyl'].iloc[0] for h in ['F', 'Cl', 'Br', 'I']]
    ax.errorbar(range(4), [r[f'{m}_QY'] for r in rows], yerr=[r[f'{m}_QY_sd'] for r in rows],
                marker='o', capsize=4, label=m)
ax.set_xticks(range(4)); ax.set_xticklabels(['F', 'Cl', 'Br', 'I'])
ax.set_xlabel('para-halogen on meso-phenyl'); ax.set_ylabel('Predicted ΦF')
ax.set_title('Heavy-atom effect probe (predicted, 5-seed ensemble)'); ax.legend()
save(fig, 'probe_heavy_atom.png')

# Sekil 4 - GATv2 dikkat: derece-normalize zenginlesme (attention_enrichment_atoms.csv)
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
at = pd.read_csv(os.path.join(R, 'attention_enrichment_atoms.csv'))
ext = pd.read_csv(os.path.join(ROOT, 'data', 'external', 'derin2018.csv'))
smi = dict(zip(ext['id'], ext['Chromophore']))
smi['4A-I*'] = 'C(c1ccc(I)cc1)(=C2C=CC(C)=[N+]2[B-]3(F)F)C4=CC=C(C)N34'
ids = [i for i in ['1A', '1B', '2A', '2B', '3A', '3B', '4A', '4B', '4A-I*'] if i in set(at['id'])]
cmap = plt.get_cmap('RdBu_r')
norm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)   # log2(zenginlesme)
def draw(s, imp, size=(1260, 1020)):
    mol = Chem.MolFromSmiles(s); AllChem.Compute2DCoords(mol)
    imp = np.clip(np.log2(imp), -1, 1)
    n = mol.GetNumAtoms()
    dr = rdMolDraw2D.MolDraw2DCairo(*size); o = dr.drawOptions()
    o.addStereoAnnotation = False; o.fixedFontSize = 34; o.bondLineWidth = 4
    rdMolDraw2D.PrepareAndDrawMolecule(dr, mol, highlightAtoms=list(range(n)),
        highlightAtomColors={i: tuple(cmap(norm(imp[i]))[:3]) for i in range(n)},
        highlightAtomRadii={i: 0.35 for i in range(n)}, highlightBonds=[])
    dr.FinishDrawing(); return Image.open(io.BytesIO(dr.GetDrawingText()))
fig, axes = plt.subplots(3, 3, figsize=(12.0, 9.9))
for ax, i in zip(axes.ravel(), ids):
    imp = at[at['id'] == i].sort_values('atom_idx')['enrichment'].values
    ax.imshow(draw(smi[i], imp)); ax.set_title(i, fontsize=13); ax.axis('off')
fig.suptitle('GATv2 attention relative to a uniform-attention (topology) baseline (5-seed ensemble)', fontsize=14)
fig.subplots_adjust(left=0.01, right=0.88, top=0.92, bottom=0.02, wspace=0.02, hspace=0.12)
cax = fig.add_axes([0.905, 0.2, 0.018, 0.6])                  # renk cubugu sekillerin disinda
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cb = fig.colorbar(sm, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
cb.ax.set_yticklabels(['≤0.5×', '0.71×', '1×', '1.41×', '≥2×']); cb.set_label('attention / topology baseline')
p_ = os.path.join(OUT, 'attention_maps.png'); fig.savefig(p_, dpi=DPI); plt.close(fig); print(p_)

# Sekil 5 - SHAP (Morgan bitleri alt yapi adlariyla)
sh = pd.read_csv(os.path.join(R, 'shap_top_features.csv'))
bits = pd.read_csv(os.path.join(R, 'shap_bits.csv'))
bmap = dict(zip(bits['bit'].astype(str), bits['substructure']))
_col = os.path.join(R, 'shap_bits_collisions.csv')
if os.path.exists(_col):                     # en sik ortam + kac farkli ortam
    cc = pd.read_csv(_col).sort_values(['bit', 'n_mol'], ascending=[True, False]).drop_duplicates('bit')
    bmap = {str(b): (f + (f'; +{n - 1} other' if n > 1 else '')) for b, f, n in zip(cc.bit, cc.substructure, cc.n_distinct_substructures)}
def nice(f):
    if f.startswith('MorganBit_'):
        b = f.split('_')[1]; return f'Morgan bit {b}' + (f' ({bmap[b]})' if b in bmap else '')
    return f.replace('solvent:', 'solvent: ').replace('chrom:', 'chromophore: ')
top = sh.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh([nice(f) for f in top.feature], top.mean_abs_shap, xerr=top.sd, color='#2c6e8f', capsize=2)
ax.tick_params(axis='y', labelsize=9.5)
ax.set_xlabel('mean |SHAP| (ΦF, 5-seed ensemble)'); ax.set_title('MLP feature attribution for ΦF — top 20')
save(fig, 'shap_summary.png')

# Sekil 6 - kuantum verimi parametrizasyonlari
q = pd.read_csv(os.path.join(R, 'qy_bimodal_raw.csv'))
gq = q.groupby(['split', 'variant'])[['MAE', 'R2', 'rho']].agg(['mean', 'std'])
order = ['direct', 'bounded', 'logit', 'two_stage']
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, met, ttl in zip(axes, ['MAE', 'R2', 'rho'], ['MAE (lower better)', 'R²', 'Spearman ρ']):
    xx = np.arange(4)
    for i, s in enumerate(['internal', 'pooled_external']):
        ax.bar(xx + i * 0.35, [gq.loc[(s, v), (met, 'mean')] for v in order], 0.35,
               yerr=[gq.loc[(s, v), (met, 'std')] for v in order], capsize=3,
               label='internal test' if i == 0 else 'publication holdout')
    ax.set_xticks(xx + 0.175); ax.set_xticklabels(order, rotation=15)
    ax.set_title(ttl); ax.axhline(0, color='gray', lw=.8)
    if met == 'MAE': ax.legend()
fig.suptitle('Modelling the bimodal quantum-yield distribution (MLP, 5 seeds)')
save(fig, 'qy_bimodal.png')

# Sekil 7 - cozucu ablasyonu
sa = pd.read_csv(os.path.join(R, 'solvent_ablation_raw.csv'))
vo = ['none', 'generic', 'physical', 'film']
lab = ['no solvent', 'generic\ndescriptors', 'physical\ndescriptors', 'physical\n+ FiLM']
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, t in zip(axes, ['ΦF (quantum yield)', 'Abs. λmax (nm)']):
    xx = np.arange(4)
    for i, s in enumerate(['internal', 'pooled_external']):
        z = sa[(sa.split == s) & (sa.target == t)]
        ax.bar(xx + i * 0.36, [z[z.variant == v].MAE.mean() for v in vo], 0.36,
               yerr=[z[z.variant == v].MAE.std() for v in vo], capsize=3,
               label='internal test' if i == 0 else 'publication holdout')
    ax.set_xticks(xx + 0.18); ax.set_xticklabels(lab, fontsize=10); ax.set_ylabel('MAE'); ax.set_title(t)
axes[0].legend()
fig.suptitle('Solvent representation ablation (MLP, multi-task, 5 seeds)')
save(fig, 'solvent_ablation.png')

# Sekil S1 - hedef dagilimlari
b = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'bodipy.csv'))
fig, axes = plt.subplots(2, 2, figsize=(9, 7))
for ax, (k, t) in zip(axes.ravel(), zip(['lambda_abs', 'lambda_em', 'QY', 'log_eps'], TARGETS)):
    v = pd.to_numeric(b[k], errors='coerce').dropna()
    ax.hist(v, bins=40, color='#3b7a57', edgecolor='white'); ax.set_title(f'{t} (n={len(v)})')
fig.suptitle('BODIPY subset — target distributions')
save(fig, 'eda_bodipy_dist.png')

# Sekil S2 - yayin-disarida-birakma kutu grafigi
lr = pd.read_csv(os.path.join(R, 'lopo_raw.csv'))
rng = np.random.default_rng(0)
lm = ['MLP', '1D-CNN', 'GATv2', 'Transformer']
fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
for ax, t in zip(axes, TARGETS):
    data = [lr[(lr.model == m) & (lr.target == t)]['MAE'].dropna().values for m in lm]
    bp = ax.boxplot(data, tick_labels=lm, showfliers=True, patch_artist=True)
    for pp in bp['boxes']: pp.set_facecolor('#cfe3ee')
    for i, dd in enumerate(data, 1):
        ax.scatter(np.full(len(dd), i) + rng.uniform(-.08, .08, len(dd)), dd, s=14, color='#2c6e8f', alpha=.75, zorder=3)
    ax.set_title(t); ax.set_ylabel('MAE per held-out publication'); ax.tick_params(axis='x', rotation=25)
fig.suptitle('Leave-one-publication-out validation: error distribution across 12 held-out studies')
save(fig, 'lopo_box.png')

# Sekil 2 - yayin holdout'u parite (extpool_noleak_predictions.csv, seed 0)
_pp = os.path.join(R, 'extpool_noleak_predictions.csv')
if os.path.exists(_pp):
    pe = pd.read_csv(_pp); pe = pe[(pe.set == 'pooled_external') & (pe.seed == 0)]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    for ax, t in zip(axes, TARGETS):
        for m in ['MLP', '1D-CNN', 'Transformer', 'GATv2']:
            z = pe[(pe.model == m) & (pe.target == t)]
            ax.scatter(z.measured, z.predicted, s=11, alpha=.5, label=m)
        lim = ax.get_xlim(); ax.plot(lim, lim, '--', color='gray', lw=1)
        ax.set_title(t, fontsize=11); ax.set_xlabel('Measured'); ax.set_ylabel('Predicted')
        if t == TARGETS[0]:
            ax.legend(fontsize=8)
    fig.suptitle('Publication-grouped holdout: 12 held-out publications (190 BODIPY dyes, seed 0)')
    save(fig, 'extpool_noleak_parity.png')

# Sekil S3 - Derin 2018 parite (tek-seed, kromofor bolmesi modelleri)
e = pd.read_csv(os.path.join(R, 'external_predictions.csv'))
COL = {'MLP': '#2ca02c', '1D-CNN': '#1f77b4', 'Transformer': '#d62728', 'GATv2': '#ff7f0e'}
UN = {'Abs. λmax (nm)': ' (nm)', 'Em. λmax (nm)': ' (nm)'}
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for ax, t in zip(axes.ravel(), ['Abs. λmax (nm)', 'Em. λmax (nm)', 'ΦF (quantum yield)', 'log ε']):
    z = e[e.target == t]; allv = [z.measured.values]
    for m in COL:
        ax.scatter(z.measured, z[m], label=m, color=COL[m], s=48, alpha=.85, edgecolor='white'); allv.append(z[m].values)
    allv = np.concatenate(allv); lo, hi = allv.min(), allv.max(); pad = (hi - lo) * .08 + 1e-6
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], '--', color='gray', lw=1)
    ax.set_title(t); ax.set_xlabel('Measured' + UN.get(t, '')); ax.set_ylabel('Predicted' + UN.get(t, '')); ax.legend(fontsize=9)
fig.suptitle('External validation — Derin et al. 2018 (8 BODIPY dyes, CHCl₃)')
save(fig, 'external_parity.png')
