"""Do AMOEBA/GK protonation-energy terms (DeprotEnergy.groovy) improve ExtraTrees pKa predictions? Same learner/folds/offset as external_benchmarks/cys_amoeba_ablation.py, current 711-site genz graph set."""
import sys, pickle, importlib.util, glob, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P)); sys.path.insert(0, str(P / 'external_benchmarks'))
from cv_common import make_folds
from cys_common import *
W = Path(os.environ.get('DEPROT_WORK', 'deprot_work'))
BURIAL = Path(os.environ.get('BURIAL_DIR', 'burial'))
def imp(n, f):
    s = importlib.util.spec_from_file_location(n, P / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
t = imp('t7c', '07c_train_trees.py'); t07 = imp('t07', '07_train.py')
F = P / 'Graph_pKa/Features_env_genz'
graphs = [g for g in pickle.load(open(F / 'env_graphs_all.pkl', 'rb'))['graphs'] if g['y'] == g['y']]
extras = pickle.load(open(F / 'site_extras.pkl', 'rb'))
key = lambda g: (g['pdb_id'], g['chain'], g['res_id'], g['res_name'])
rn = np.array([g['res_name'] for g in graphs]); y = np.array([g['y'] for g in graphs])
mp = np.array([t.MODEL_PKA[r] for r in rn]); pk = np.array([extras.get(key(g), {}).get('propka', np.nan) for g in graphs], float)
off = np.where(np.isnan(pk) | np.isin(rn, ['CYS', 'TYR']), mp, pk)
oh = np.array([[r == q for q in t.RES_TYPES] for r in rn], float)
pkf = np.column_stack([np.where(np.isnan(pk), 0.0, pk - mp), np.isnan(pk)])
D = np.stack([t.descriptors(g)[0] for g in graphs])
cl = t07._seq30_clusters(P.parent / 'data/manifest.csv'); groups = [cl.get(g['pdb_id'], g['pdb_id']) for g in graphs]
folds = [(np.concatenate([a, b]), c) for a, b, c in make_folds(groups, 10, 42, 0.15)]
bur = pd.read_csv(BURIAL / 'burial_genz.csv')
assert len(bur) == len(graphs) and (bur.pdb.values == np.array([g['pdb_id'] for g in graphs])).all()
nh10 = bur.nh10.values

# protonation-energy features
COMP = ['phys', 'vdw', 'perm', 'pol', 'solv']
rows = []
for f in glob.glob(str(W / 'work/*/deprot.csv')):
    pid = f.split('/')[-2]; d = pd.read_csv(f)
    if d.empty: continue
    d['phys'] = d.total - d.bias
    for (ch, rnum), s in d.groupby(['chain', 'resnum']):
        p = s[s.titr == 1.0].sort_values('phys').iloc[0]; q = s[s.titr == 0.0].sort_values('phys').iloc[0]
        r = {'pdb': pid, 'chain': str(ch), 'res_id': int(rnum)}
        for c in COMP: r['d_' + c] = p[c] - q[c]                       # E(protonated) - E(deprotonated), kcal/mol
        tp, tq = s[s.titr == 1.0].phys, s[s.titr == 0.0].phys
        r['taut_gap'] = max(tp.max() - tp.min(), tq.max() - tq.min())
        rows.append(r)
E = pd.DataFrame(rows)
print('energy rows:', len(E), 'from', E.pdb.nunique(), 'proteins', flush=True)
idx = {(r.pdb, r.chain, r.res_id): i for i, r in E.iterrows()}
cols = ['d_' + c for c in COMP] + ['taut_gap']
Ef = np.full((len(graphs), len(cols)), np.nan)
for i, g in enumerate(graphs):
    j = idx.get((g['pdb_id'], str(g['chain']), int(g['res_id'])))
    if j is not None: Ef[i] = E.loc[j, cols].values
have = ~np.isnan(Ef[:, 0])
# physics shift on a pKa scale: -(dE - median dE of that residue type) / 1.364 ; medians are label-free
shift = np.full(len(graphs), np.nan)
for r in np.unique(rn):
    m = (rn == r) & have
    if m.any(): shift[m] = -(Ef[m, 0] - np.median(Ef[m, 0])) / 1.364
print('sites with energies:', int(have.sum()), 'of', len(graphs), '; by type:', pd.Series(rn[have]).value_counts().to_dict(), flush=True)
m4 = have & np.isin(rn, ['ASP', 'GLU', 'HIS', 'LYS', 'CYS'])
for r in ['ASP', 'GLU', 'HIS', 'LYS', 'CYS']:
    m = have & (rn == r)
    if m.sum() > 5:
        print(f'  corr(physics shift, expt shift) {r}: r={np.corrcoef(shift[m], (y - mp)[m])[0,1]:+.2f} (n={m.sum()})')
PH = np.column_stack([np.nan_to_num(Ef), np.nan_to_num(shift), ~have])

cfg = {'propka+onehot': [oh, pkf], 'propka+onehot+energy': [oh, pkf, PH],
       'full': [D, oh, pkf], 'full+energy': [D, oh, pkf, PH]}
rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
ERR = {}
out = pd.DataFrame(dict(pdb=[g['pdb_id'] for g in graphs], chain=[g['chain'] for g in graphs], res_id=[g['res_id'] for g in graphs], rn=rn, y=y, nh10=nh10))
for name, blocks in cfg.items():
    X = np.column_stack(blocks); p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = np.mean([ExtraTreesRegressor(n_estimators=600, min_samples_leaf=2, max_features=0.4, random_state=s, n_jobs=-1).fit(X[tr], (y - off)[tr]).predict(X[te]) for s in (1, 2, 3)], axis=0) + off[te]
    ERR[name] = p - y; out[name] = p
    print(f'{name:24s} RMSE {rmse(p - y):.3f}  feats {X.shape[1]}', flush=True)
out.to_csv(W / 'predictions.csv', index=False)

rng = np.random.default_rng(0); pid = out.pdb.values
bur3 = pd.qcut(nh10, 3, labels=['exposed', 'intermediate', 'buried']).astype(str)
def paired(a, b, m):
    ea, eb = ERR[a][m], ERR[b][m]; gs = pid[m]; ug = np.unique(gs); ix = {g: np.where(gs == g)[0] for g in ug}
    bs = [rmse(eb[i]) - rmse(ea[i]) for i in (np.concatenate([ix[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000))]
    return rmse(eb) - rmse(ea), *np.percentile(bs, [2.5, 97.5])
strata = [('all', np.ones(len(y), bool))] + [(r, rn == r) for r in ['ASP', 'GLU', 'HIS', 'LYS', 'CYS', 'TYR']] + [(b, bur3 == b) for b in ['exposed', 'intermediate', 'buried']]
for a, b in [('full+energy', 'full'), ('propka+onehot+energy', 'propka+onehot')]:
    print(f'\nGain from energy terms: RMSE({b}) - RMSE({a}); >0 = energy terms help')
    res = []
    for lab, m in strata:
        g, lo, hi = paired(a, b, m)
        res.append(dict(stratum=lab, n=int(m.sum()), RMSE_with=round(rmse(ERR[a][m]), 3), RMSE_without=round(rmse(ERR[b][m]), 3), gain=round(g, 3), CI95=f'[{lo:+.3f}, {hi:+.3f}]'))
    print(pd.DataFrame(res).to_string(index=False))
print('EVAL_DONE')
