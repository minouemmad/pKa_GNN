"""Per-site burial descriptors for labelled sites in the env-graph pickles (row order = graph order)."""
import os, pickle, numpy as np, pandas as pd
from pathlib import Path
P = str(Path(__file__).resolve().parents[1] / 'Graph_pKa') + '/'
B = os.environ.get('BURIAL_DIR', 'burial')
os.makedirs(B, exist_ok=True)
for tag, path in [('genz', P + 'Features_env_genz/env_graphs_all.pkl'),
                  ('rotopt', P + 'Features_env_rotopt/env_graphs_all_v2.pkl')]:
    blob = pickle.load(open(path, 'rb'))
    names = blob.get('graph_features', [])
    rows = []
    for g in blob['graphs']:
        if g['y'] != g['y']:
            continue
        x = g['x']; d = np.linalg.norm(g['pos'], axis=1)
        heavy = x[:, 4] < 0.5                     # el_H is node feature index 4
        tgt = x[:, 6] > 0.5                       # in_target
        env = heavy & ~tgt
        r = dict(pdb=g['pdb_id'], chain=g['chain'], res_id=g['res_id'], res=g['res_name'], y=g['y'],
                 nh6=int((env & (d < 6)).sum()), nh8=int((env & (d < 8)).sum()), nh10=int((env & (d < 10)).sum()))
        gf = g['graph_feat']
        for n in ('exposure_15A', 'n_heavy_15A', 'n_heavy_20A'):
            if n in names and len(gf) == len(names):
                r[n] = float(gf[names.index(n)])
        rows.append(r)
    pd.DataFrame(rows).to_csv(f'{B}/burial_{tag}.csv', index=False)
    print(tag, len(rows), names, flush=True)
    del blob
