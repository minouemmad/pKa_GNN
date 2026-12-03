"""RMSE by burial tercile: AMOEBA electrostatics on vs off (690-site ablation), and structure descriptors on vs off (566-site benchmark)."""
import os, numpy as np, pandas as pd
from pathlib import Path
B = os.environ.get('BURIAL_DIR', 'burial') + '/'
R = str(Path(__file__).resolve().parents[1]) + '/'
rng = np.random.default_rng(0)
rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))

def table(df, a, b, grp, label):
    print(f'\n### {label}: {a} vs {b}  (n={len(df)})')
    df = df.copy()
    df['bur'] = pd.qcut(df.nh10, 3, labels=['exposed', 'intermediate', 'buried'])
    edges = df.groupby('bur', observed=True).nh10.agg(['min', 'max'])
    out = []
    for lev, d in [('all', df)] + list(df.groupby('bur', observed=True)):
        ea, eb = (d[a] - d.y).values, (d[b] - d.y).values
        diff = rmse(eb) - rmse(ea)
        gs = d[grp].values; ug = np.unique(gs); idx = {g: np.where(gs == g)[0] for g in ug}
        boots = []
        for _ in range(2000):
            ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
            boots.append(rmse(eb[ii]) - rmse(ea[ii]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rng_s = '' if lev == 'all' else f"{int(edges.loc[lev,'min'])}-{int(edges.loc[lev,'max'])}"
        out.append(dict(stratum=lev, heavy_atoms_10A=rng_s, n=len(d), RMSE_with=round(rmse(ea), 2),
                        RMSE_without=round(rmse(eb), 2), gain=round(diff, 3), CI95=f'[{lo:+.2f}, {hi:+.2f}]'))
    print(pd.DataFrame(out).to_string(index=False))

# 1) AMOEBA electrostatics ablation (genz structures, ExtraTrees, hybrid offset, 3 seeds)
ab = pd.read_csv(R + 'external_benchmarks/results/cys_ablation_predictions.csv')
bz = pd.read_csv(B + 'burial_genz.csv')
bz = bz.rename(columns={'pdb':'PDB_ID','res_id':'Residue_Number','res':'rn'})
bz['y'] = bz.y.round(2); ab['y'] = ab.y.round(2)
k = ['PDB_ID','Residue_Number','rn','y']
bz = bz.drop_duplicates(k)
n0 = len(ab); ab = ab.merge(bz[k + ['nh10']], on=k, how='inner')
print('ablation sites matched:', len(ab), 'of', n0)
ab['grp'] = ab.PDB_ID
table(ab, 'full', 'no_electrostatics', 'grp', 'AMOEBA electrostatics (690 sites)')
table(ab[ab.rn != 'CYS'], 'full', 'no_electrostatics', 'grp', 'AMOEBA electrostatics, excluding Cys')

# 2) 566-site benchmark: ExtraTrees PROPKA offset with vs without structure descriptors
br = pd.read_csv(B + 'burial_rotopt.csv')
inv = {'Aspartate':'ASP','Glutamate':'GLU','Histidine':'HIS','Lysine':'LYS','Cysteine':'CYS','Tyrosine':'TYR'}
def load(run):
    p = pd.read_csv(R + f'Graph_pKa/Results_env/{run}/predictions.csv')
    p['res'] = p.Residue_Name.map(inv)
    return p.groupby(['PDB_ID','Chain_ID','Residue_Number','res'], as_index=False).agg(y=('True_pKa','mean'), pred=('Predicted_pKa','mean'), Cluster=('Cluster','first'))
s, n = load('et2_struct_offpropka'), load('et2_offpropka_nostruct')
m = s.merge(n, on=['PDB_ID','Chain_ID','Residue_Number','res'], suffixes=('_s','_n'))
m = m.merge(br.drop_duplicates(['pdb','chain','res_id','res']), left_on=['PDB_ID','Chain_ID','Residue_Number','res'], right_on=['pdb','chain','res_id','res'])
m = m.rename(columns={'pred_s':'with_struct','pred_n':'no_struct','y_s':'yy'}).drop(columns='y').rename(columns={'yy':'y'})
table(m, 'with_struct', 'no_struct', 'Cluster_s', 'Structure descriptors on 566-site benchmark')
