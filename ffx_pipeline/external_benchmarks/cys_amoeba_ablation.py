"""AMOEBA-physics ablation and thiolate-environment descriptors, same structures, same folds, same learner."""
import os
import sys, pickle, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P)); sys.path.insert(0, str(P / 'external_benchmarks'))
from cv_common import make_folds
from cys_common import *
def imp(n, f):
    s = importlib.util.spec_from_file_location(n, P / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
t = imp('t7c', '07c_train_trees.py'); t07 = imp('t07', '07_train.py')
F = P / 'Graph_pKa/Features_env_genz'; W = Path(os.environ.get('EXT_WORK', 'ext_work'))
graphs = [g for g in pickle.load(open(F / 'env_graphs_all.pkl', 'rb'))['graphs'] if g['y'] == g['y']]
extras = pickle.load(open(F / 'site_extras.pkl', 'rb'))
key = lambda g: (g['pdb_id'], g['chain'], g['res_id'], g['res_name'])
rn = np.array([g['res_name'] for g in graphs]); y = np.array([g['y'] for g in graphs])
mp = np.array([t.MODEL_PKA[r] for r in rn]); pk = np.array([extras.get(key(g), {}).get('propka', np.nan) for g in graphs], float)
off = np.where(np.isnan(pk) | np.isin(rn, ['CYS', 'TYR']), mp, pk)               # hybrid offset
oh = np.array([[r == q for q in t.RES_TYPES] for r in rn], float)
pkf = np.column_stack([np.where(np.isnan(pk), 0.0, pk - mp), np.isnan(pk)])
GEO = np.stack([geo_features(g) for g in graphs])
cl = t07._seq30_clusters(P.parent / 'data/manifest.csv'); groups = [cl.get(g['pdb_id'], g['pdb_id']) for g in graphs]
folds = [(np.concatenate([a, b]), c) for a, b, c in make_folds(groups, 10, 42, 0.15)]
def X_for(mode, geo):
    D = np.stack([t.descriptors(ablate(g, mode))[0] for g in graphs])
    blocks = [D, oh, pkf] + ([GEO] if geo else [])
    return np.column_stack(blocks)
configs = [('full', False), ('no_induced', False), ('no_dipoles', False), ('no_electrostatics', False),
           ('full', True), ('no_electrostatics', True)]
cys = rn == 'CYS'; four = np.isin(rn, ['ASP', 'GLU', 'HIS', 'LYS'])
ERR = {}; out = pd.DataFrame(dict(PDB_ID=[g['pdb_id'] for g in graphs], Residue_Number=[g['res_id'] for g in graphs], rn=rn, y=y, offset=off))
for mode, geo in configs:
    X = X_for(mode, geo); name = mode + ('+geo' if geo else ''); p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = np.mean([ExtraTreesRegressor(n_estimators=600, min_samples_leaf=2, max_features=0.4, random_state=s, n_jobs=-1).fit(X[tr], (y - off)[tr]).predict(X[te]) for s in (1, 2, 3)], axis=0) + off[te]
    out[name] = p; ERR[name] = p - y
    lo, hi = boot(ERR[name][cys])
    print('%-24s all %.3f | Asp/Glu/His/Lys %.3f | Cys %.2f [%.2f, %.2f] | Tyr %.2f | feats %d' % (name, rmse(p, y), rmse(p[four], y[four]), rmse(p[cys], y[cys]), lo, hi, rmse(p[rn == 'TYR'], y[rn == 'TYR']), X.shape[1]), flush=True)
out.to_csv(W / 'out/cys_ablation_predictions.csv', index=False)
print('\nPaired differences in RMSE (row minus full), 95% interval over sites:')
for name in ERR:
    if name == 'full': continue
    for lab, m in [('Cys', cys), ('Asp/Glu/His/Lys', four), ('all', np.ones(len(y), bool))]:
        d, (lo, hi) = boot_diff(ERR[name][m], ERR['full'][m]); print('  %-24s %-16s %+.3f [%+.3f, %+.3f]' % (name, lab, d, lo, hi))
print('ABLATION_DONE')
