"""Score the Cys-only two-state AMOEBA/GK physics pKa: alone, and as an extra feature (same folds, same learner)."""
import os
import sys, glob, pickle, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P)); sys.path.insert(0, str(P / 'external_benchmarks'))
from cv_common import make_folds
from cys_common import *
def imp(n, f):
    s = importlib.util.spec_from_file_location(n, P / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
t = imp('t7c', '07c_train_trees.py'); t07 = imp('t07', '07_train.py')
REF_PEPTIDE, MODEL = 3.36, 8.55
ph = pd.concat([pd.read_csv(f).assign(pdb_id=f.split('/')[-4]) for f in glob.glob(str(P / 'data/fixed_pdbs_v2/*/mbcys/c_*/mc_pka.csv'))])
ph = ph.rename(columns={'chain': 'chain', 'res_id': 'res_id'}); ph['res_id'] = ph.res_id.astype(int)
F = P / 'Graph_pKa/Features_env_genz'
graphs = [g for g in pickle.load(open(F / 'env_graphs_all.pkl', 'rb'))['graphs'] if g['y'] == g['y']]
extras = pickle.load(open(F / 'site_extras.pkl', 'rb')); key = lambda g: (g['pdb_id'], g['chain'], g['res_id'], g['res_name'])
rn = np.array([g['res_name'] for g in graphs]); y = np.array([g['y'] for g in graphs])
look = {(r.pdb_id, str(r.chain), r.res_id): (r.pKa_phys, bool(r.censored)) for r in ph.itertuples()}
phys = np.array([look.get((g['pdb_id'], g['chain'], g['res_id']), (np.nan, False))[0] if g['res_name'] == 'CYS' else np.nan for g in graphs])
cys = rn == 'CYS'; have = cys & np.isfinite(phys)
print('Cys sites %d, with physics pKa %d' % (cys.sum(), have.sum()))
shift = phys - REF_PEPTIDE; est = MODEL + shift
e = y[have] - 0
print('--- physics alone on %d Cys: raw pKa_phys RMSE %.2f | referenced to peptide (8.55 + phys - 3.36) RMSE %.2f | label SD %.2f' % (have.sum(), rmse(phys[have], y[have]), rmse(est[have], y[have]), y[have].std()))
print('    Pearson(phys shift, expt shift) %.2f | Spearman %.2f' % (pearsonr(shift[have], y[have] - MODEL)[0], spearmanr(shift[have], y[have] - MODEL)[0]))
A = np.polyfit(shift[have], y[have], 1); print('    best linear map of physics to expt (in-sample): slope %.2f, RMSE %.2f' % (A[0], rmse(np.polyval(A, shift[have]), y[have])))
mp = np.array([t.MODEL_PKA[r] for r in rn]); pk = np.array([extras.get(key(g), {}).get('propka', np.nan) for g in graphs], float)
oh = np.array([[r == q for q in t.RES_TYPES] for r in rn], float); pkf = np.column_stack([np.where(np.isnan(pk), 0.0, pk - mp), np.isnan(pk)])
D = np.stack([t.descriptors(g)[0] for g in graphs])
cl = t07._seq30_clusters(P.parent / 'data/manifest.csv'); groups = [cl.get(g['pdb_id'], g['pdb_id']) for g in graphs]
folds = [(np.concatenate([a, b]), c) for a, b, c in make_folds(groups, 10, 42, 0.15)]
PH = np.column_stack([np.where(have, shift, 0.0), have.astype(float)])
offs = {'hybrid': np.where(np.isnan(pk) | np.isin(rn, ['CYS', 'TYR']), mp, pk), 'propka': np.where(np.isnan(pk), mp, pk)}
ERR = {}; four = np.isin(rn, ['ASP', 'GLU', 'HIS', 'LYS'])
for on, off in offs.items():
    for tag, X in [('base', np.column_stack([D, oh, pkf])), ('+physics', np.column_stack([D, oh, pkf, PH]))]:
        p = np.zeros(len(y))
        for tr, te in folds:
            p[te] = np.mean([ExtraTreesRegressor(n_estimators=600, min_samples_leaf=2, max_features=0.4, random_state=s, n_jobs=-1).fit(X[tr], (y - off)[tr]).predict(X[te]) for s in (1, 2, 3)], axis=0) + off[te]
        ERR[(on, tag)] = p - y; lo, hi = boot(ERR[(on, tag)][have])
        print('offset %-7s %-9s all %.3f | ADHL %.3f | Cys(with physics, n=%d) %.2f [%.2f, %.2f]' % (on, tag, rmse(p, y), rmse(p[four], y[four]), have.sum(), rmse(p[have], y[have]), lo, hi), flush=True)
    d, (lo, hi) = boot_diff(ERR[(on, '+physics')][have], ERR[(on, 'base')][have]); print('   paired change in Cys RMSE from adding physics: %+.3f [%+.3f, %+.3f]' % (d, lo, hi))
pd.DataFrame(dict(PDB_ID=[g['pdb_id'] for g in graphs], res=[g['res_id'] for g in graphs], rn=rn, y=y, phys=phys)).to_csv(os.path.join(os.environ.get('EXT_WORK', 'ext_work'), 'ext/out/cys_physics_sites.csv'), index=False)
print('PHYS_EVAL_DONE')
