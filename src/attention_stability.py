"""attention_stability.py - GATv2 dikkat haritalarinin seed'ler arasi kararliligi.
ckpt_GATv2_s0..s4.pt (kromofor bolmesi, multiseed.py) ile Derin 2018'in 8 bileşigi + 4A-I* icin
seed basina atom onem vektoru hesaplanir (attention_maps.py ile ayni tanim, CHCl3).
  - bilesik basina seed ciftleri arasi Spearman korelasyonu (10 cift)
  - seed basina bolge ortalamalari (BF2 / pyrrole N / other), sonra seed'ler arasi ort ± s.s.
  - bor atomunun seed basina ilk uc atom icinde olma orani
DERECE/TOPOLOJI DUZELTMESI: kaynak yonunde toplanan dikkat, atomun komsu sayisiyla buyur
(GATv2Conv self-loop ekler; her hedef dugumun gelen agirliklari 1'e toplanir). Tekduze dikkat
(alpha = 1/gelen_derece, self-loop dahil) altinda ayni toplam, saf topoloji taban cizgisidir.
Zenginlesme = (ogrenilmis / taban), molekul icinde ortalamaya bolunmus (1 = topolojiden beklenen).
Cikti: results/attention_stability_pairs.csv, attention_stability_regions.csv,
       attention_enrichment_atoms.csv (atom basina ensemble zenginlesme), attention_enrichment_summary.csv
Calistir: python src/attention_stability.py   (GPU gerekmez, CPU'da da birkac dakikada biter)
"""
import os, sys, itertools
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from rdkit import Chem

from data_loader import load_features, _to_data, _tgt_stats
from model import GATv2Net
from train import DEVICE, RESULTS
from feature_extraction import mol_to_graph, global_desc  # noqa
from attention_maps import atom_importance, region_of, SEEDS, EXT_CSV

CORE_I = "C(c1ccc(I)cc1)(=C2C=CC(C)=[N+]2[B-]3(F)F)C4=CC=C(C)N34"

def uniform_baseline(edge_index, n):
    """Tekduze dikkat: her hedef i icin gelen kenarlar (self-loop dahil) esit agirlikli.
    Kaynak j'nin topladigi = sum_{i: j->i} 1/indeg(i). GATv2Conv'un varsayilan self-loop'u eklenir."""
    src = list(edge_index[0]) + list(range(n)); dst = list(edge_index[1]) + list(range(n))
    indeg = np.bincount(dst, minlength=n).astype(float)
    base = np.zeros(n)
    for a, b in zip(src, dst):
        base[a] += 1.0 / indeg[b]
    return base

def per_seed_importance(smiles, meta, models):
    sdm = np.array(meta['solv_desc_mean'], dtype=np.float32)
    sds = np.array(meta['solv_desc_std'], dtype=np.float32)
    tm, ts = _tgt_stats(meta)
    sample = {'graph': mol_to_graph(smiles), 'solv_desc': global_desc('ClC(Cl)Cl').astype(np.float32),
              'targets': np.zeros(4, dtype=np.float32), 'mask': np.zeros(4, dtype=np.float32)}
    data = _to_data(sample, sdm, sds, tm, ts).to(DEVICE)
    data.batch = torch.zeros(data.x.size(0), dtype=torch.long, device=DEVICE)
    return [atom_importance(m, data) for m in models]

def main():
    _, meta = load_features()
    models = []
    for s in SEEDS:
        m = GATv2Net(); m.load_state_dict(torch.load(os.path.join(RESULTS, f'ckpt_GATv2_s{s}.pt'),
                                                     map_location=DEVICE))
        models.append(m.to(DEVICE).eval())
    df = pd.read_csv(EXT_CSV)[['id', 'Chromophore']]
    df = pd.concat([df, pd.DataFrame([{'id': '4A-I*', 'Chromophore': CORE_I}])], ignore_index=True)

    pairs, atoms, boron_top3, enr_rows = [], [], [], []
    for _, r in df.iterrows():
        imps = per_seed_importance(r['Chromophore'], meta, models)
        mol = Chem.MolFromSmiles(r['Chromophore'])
        regions = [region_of(mol, i) for i in range(mol.GetNumAtoms())]
        b_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == 'B'][0]
        base = uniform_baseline(mol_to_graph(r['Chromophore'])['edge_index'], mol.GetNumAtoms())
        b_rank_base = int((base > base[b_idx]).sum()) + 1
        for s, imp in zip(SEEDS, imps):
            e = (imp / base); e = e / e.mean()
            for k in range(mol.GetNumAtoms()):
                enr_rows.append({'id': r['id'], 'seed': s, 'atom_idx': k,
                                 'symbol': mol.GetAtomWithIdx(k).GetSymbol(), 'region': regions[k],
                                 'enrichment': float(e[k]), 'baseline': float(base[k] / base.max()),
                                 'boron_rank_baseline': b_rank_base})
        for (i, a), (j, b) in itertools.combinations(enumerate(imps), 2):
            pairs.append({'id': r['id'], 'seed_a': SEEDS[i], 'seed_b': SEEDS[j],
                          'spearman': float(spearmanr(a, b).statistic)})
        for s, imp in zip(SEEDS, imps):
            boron_top3.append({'id': r['id'], 'seed': s, 'boron_in_top3': int(b_idx in np.argsort(-imp)[:3])})
            for k, reg in enumerate(regions):
                atoms.append({'id': r['id'], 'seed': s, 'region': reg, 'importance': float(imp[k])})

    pairs = pd.DataFrame(pairs); atoms = pd.DataFrame(atoms); bt = pd.DataFrame(boron_top3)
    pairs.to_csv(os.path.join(RESULTS, 'attention_stability_pairs.csv'), index=False)
    reg = atoms.groupby(['seed', 'region'])['importance'].mean().unstack()
    reg.to_csv(os.path.join(RESULTS, 'attention_stability_regions.csv'))

    print('=== Seed ciftleri arasi Spearman (bilesik basina ort ± s.s.) ===')
    print(pairs.groupby('id')['spearman'].agg(['mean', 'std']).round(3).to_string())
    print(f"\nTum ciftler: {pairs.spearman.mean():.3f} ± {pairs.spearman.std():.3f} (n={len(pairs)})")
    print('\n=== Bolge ortalama onemi, seed basina ===')
    print(reg.round(3).to_string())
    print('\nSeed\'ler arasi ort ± s.s.:')
    for c in reg.columns:
        print(f"  {c}: {reg[c].mean():.3f} ± {reg[c].std():.3f}")
    print(f"\nBF2 > diger bolge olan seed sayisi: {int((reg['BF2'] > reg['other']).sum())}/{len(reg)}")
    print(f"Bor ilk uc atomda: {bt.boron_in_top3.sum()}/{len(bt)} (bilesik x seed)")

    # --- derece-normalize zenginlesme ---
    en = pd.DataFrame(enr_rows)
    print(f"\nTekduze-dikkat taban cizgisinde borun sirasi (molekul basina): "
          f"{en.drop_duplicates('id').boron_rank_baseline.tolist()}")
    atom_ens = (en.groupby(['id', 'atom_idx', 'symbol', 'region'])['enrichment']
                  .agg(['mean', 'std']).reset_index().rename(columns={'mean': 'enrichment', 'std': 'sd'}))
    atom_ens.to_csv(os.path.join(RESULTS, 'attention_enrichment_atoms.csv'), index=False)
    # meso-aril ipso karbonu: meso C'ye bagli aromatik C (alkil-meso boyalarda yok)
    summ = []
    for key, col in [('region', 'region'), ('element', 'symbol')]:
        # once molekul icinde ortala, sonra molekuller uzerinden (buyuk molekuller fazla agirlik almasin)
        per_seed = (en.groupby(['seed', 'id', col])['enrichment'].mean()
                      .groupby(['seed', col]).mean().unstack())
        for c in per_seed.columns:
            summ.append({'group_type': key, 'group': c, 'mean': per_seed[c].mean(), 'sd': per_seed[c].std(),
                         'n_seeds_above_1': int((per_seed[c] > 1).sum())})
    # ipso karbon
    ipso = []
    for _, r in df.iterrows():
        mol = Chem.MolFromSmiles(r['Chromophore'])
        meso = [a for a in mol.GetAtoms() if a.GetSymbol() == 'C' and not a.GetIsAromatic()
                and a.IsInRingSize(6) and any(nb.GetSymbol() == 'C' and nb.GetIsAromatic() and not nb.IsInRingSize(5)
                                               for nb in a.GetNeighbors())]
        for a in meso:
            for nb in a.GetNeighbors():
                if nb.GetIsAromatic() and not nb.IsInRingSize(5):
                    ipso.append((r['id'], nb.GetIdx()))
    if ipso:
        sel = en.set_index(['id', 'atom_idx']).loc[ipso].reset_index()
        ps = sel.groupby(['seed', 'id'])['enrichment'].mean().groupby('seed').mean()
        summ.append({'group_type': 'site', 'group': 'meso-aryl ipso C', 'mean': ps.mean(), 'sd': ps.std(),
                     'n_seeds_above_1': int((ps > 1).sum())})
    summ = pd.DataFrame(summ).round(3)
    summ.to_csv(os.path.join(RESULTS, 'attention_enrichment_summary.csv'), index=False)
    print('\n=== Derece-normalize dikkat zenginlesmesi (1 = topolojiden beklenen; seed ort ± s.s.) ===')
    print(summ.to_string(index=False))

if __name__ == '__main__':
    main()
