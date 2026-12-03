"""Exact like-for-like on KaML's dataset: identical sites, identical folds, 2 learners x 4 feature sets x 2 offsets."""
import os
import sys, pickle, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from catboost import CatBoostRegressor
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P)); sys.path.insert(0, str(P / 'external_benchmarks'))
from cys_common import *
s = importlib.util.spec_from_file_location('t7c', P / '07c_train_trees.py'); t = importlib.util.module_from_spec(s); s.loader.exec_module(t)
W = Path(os.environ.get('EXT_WORK', 'ext_work')); K = Path(os.environ.get('EXT_PKA', 'ext_pka')) / 'KaML/KaML-CBTrees/train_test_split'
F = P / 'Graph_pKa/Features_fast_kaml'
graphs = pickle.load(open(F / 'env_graphs_all.pkl', 'rb'))['graphs']; extras = pickle.load(open(F / 'site_extras.pkl', 'rb'))
key = lambda g: (g['pdb_id'], g['chain'], g['res_id'], g['res_name'])
rn = np.array([g['res_name'] for g in graphs]); y = np.array([g['y'] for g in graphs])
mp = np.array([t.MODEL_PKA[r] for r in rn]); pk = np.array([extras.get(key(g), {}).get('propka', np.nan) for g in graphs], float)
offs = {'model': mp, 'hybrid': np.where(np.isnan(pk) | np.isin(rn, ['CYS', 'TYR']), mp, pk)}
oh = np.array([[r == q for q in t.RES_TYPES] for r in rn], float)
D = np.stack([t.descriptors(g)[0] for g in graphs]); GEO = np.stack([geo_features(g) for g in graphs])
XO = np.column_stack([D, oh, np.where(np.isnan(pk), 0.0, pk - mp), np.isnan(pk)])
num = ['com_min_d0_polar','com_min_d1_polar','com_min_d0_nonpolar','com_min_d1_nonpolar','com_min_d0_bb_NH','com_min_d1_bb_NH','com_min_d0_neg_O','com_min_d1_neg_O','com_min_d0_pos_N','com_min_d1_pos_N','com_min_d0_hbond_o','com_min_d1_hbond_o','com_min_d0_hbond_n','com_min_d1_hbond_n','com_min_d0_hbond_h','com_min_d1_hbond_h','com_min_d0_C_SG','com_min_d1_C_SG','com_n_hv_6','com_n_hv_9','com_n_hv_12','com_n_hv_15','com_npolar_5','com_npolar_10','com_npolar_15','com_polar_5','com_polar_10','com_polar_15','DA1','DA2','DD1','DD2','flexibility','n_sc_C','model_pka','buried_ratio','metal']
cat = ['rss', 'rp2ss', 'rp4ss', 'rm2ss', 'rm4ss', 'charge', 'group_code']
def rd(f):
    d = pd.read_csv(f, keep_default_na=False); d['PDB_ID'] = d.PDB_ID.astype(str).str.upper()
    d['ck'] = d.PDB_ID + '_' + d.Chain.astype(str).str.strip() + '_' + d.Res_Name.str.strip() + '_' + d.Res_ID.astype(str); return d
full = pd.concat([rd(K / 'train0.csv'), rd(K / 'test0.csv')]).drop_duplicates('ck').reset_index(drop=True)
kidx = {k: i for i, k in enumerate(full.ck)}
ck = np.array(['%s_%s_%s_%s' % (g['pdb_id'], g.get('label_chain', g['chain']), g['res_name'], g['res_id']) for g in graphs])
ki = np.array([kidx[k] for k in ck]); kf = full.iloc[ki].reset_index(drop=True)
KN = kf[num].apply(pd.to_numeric, errors='coerce').fillna(999).values; KC = kf[cat].astype(str)
codes = {c: {v: i for i, v in enumerate(sorted(KC[c].unique()))} for c in cat}; KCc = np.column_stack([KC[c].map(codes[c]).values for c in cat])
uni = kf.Uniprot_ID.astype(str).str.split('-').str[0].values
assert np.abs(pd.to_numeric(kf.Expt_pKa).values - y).max() < 1e-6
folds = list(GroupKFold(n_splits=10).split(XO, y, uni))
print('sites', len(y), 'Cys', int((rn == 'CYS').sum()), 'UniProt groups', len(set(uni)), 'folds', len(folds), flush=True)
def numeric(fs):
    return {'O': XO, 'OG': np.column_stack([XO, GEO]), 'K': np.column_stack([KN, KCc]), 'OK': np.column_stack([XO, KN, KCc]), 'OGK': np.column_stack([XO, GEO, KN, KCc])}[fs]
def frame(fs):
    """DataFrame for CatBoost, KaML categoricals as strings."""
    parts = []
    if 'O' in fs: parts.append(pd.DataFrame(XO, columns=['o%d' % i for i in range(XO.shape[1])]))
    if 'G' in fs: parts.append(pd.DataFrame(GEO, columns=['g_' + n for n in GEO_NAMES]))
    if 'K' in fs: parts += [pd.DataFrame(KN, columns=['k_' + c for c in num]), KC.add_prefix('kc_')]
    df = pd.concat(parts, axis=1); return df, [c for c in df.columns if c.startswith('kc_')]
def fit_pred(learner, fs, tr, te, yt):
    if learner == 'ET':
        X = numeric(fs); return ExtraTreesRegressor(n_estimators=600, min_samples_leaf=2, max_features=0.4, random_state=42, n_jobs=-1).fit(X[tr], yt[tr]).predict(X[te])
    df, cats = frame(fs)
    m = CatBoostRegressor(iterations=800, depth=6, learning_rate=0.05, random_seed=42, verbose=0, thread_count=16, cat_features=cats)
    return m.fit(df.iloc[tr], yt[tr]).predict(df.iloc[te])
rows = {}; ERR = {}
for fs in ['K', 'O', 'OG', 'OK', 'OGK']:
    for learner in ['CB', 'ET']:
        for on in ['model', 'hybrid']:
            off = offs[on]; yt = y - off; p = np.zeros(len(y))
            for tr, te in folds: p[te] = fit_pred(learner, fs, tr, te, yt) + off[te]
            name = '%s | %s | offset %s' % (fs, learner, on); rows[name] = p; ERR[name] = p - y
            c = rn == 'CYS'; lo, hi = boot(ERR[name][c]); f4 = np.isin(rn, ['ASP', 'GLU', 'HIS', 'LYS'])
            print('%-26s all %.3f | ADHL %.3f | Cys %.2f [%.2f, %.2f] | Tyr %.2f' % (name, rmse(p, y), rmse(p[f4], y[f4]), rmse(p[c], y[c]), lo, hi, rmse(p[rn == 'TYR'], y[rn == 'TYR'])), flush=True)
out = pd.DataFrame(dict(ck=ck, rn=rn, y=y, uniprot=uni)); 
for k, v in rows.items(): out[k] = v
out.to_csv(W / 'out/cys_kaml_1to1_predictions.csv', index=False)
ref = 'K | CB | offset model'; c = rn == 'CYS'
print('\nCys, paired difference vs KaML recipe (%s), RMSE units, 95%% interval:' % ref)
for n in ERR:
    if n != ref: d, (lo, hi) = boot_diff(ERR[n][c], ERR[ref][c]); print('  %-26s %+.2f [%+.2f, %+.2f]' % (n, d, lo, hi))
print('KAML1TO1_DONE')
