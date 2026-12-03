"""Our model on pKALM's published train/test split (sites we have structures for)."""
import os
import sys, pickle, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
P=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(P))
spec=importlib.util.spec_from_file_location('t7c',P/'07c_train_trees.py'); t=importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
W=Path(os.environ.get('EXT_WORK', 'ext_work')); E=Path(os.environ.get('EXT_PKA', 'ext_pka')) / 'pKALM/data'
F=P/'Graph_pKa/Features_env_genz'
graphs=[g for g in pickle.load(open(F/'env_graphs_all.pkl','rb'))['graphs'] if g['y']==g['y']]
extras=pickle.load(open(F/'site_extras.pkl','rb'))
key=lambda g:(g['pdb_id'],g['chain'],g['res_id'],g['res_name'])
D=np.stack([t.descriptors(g)[0] for g in graphs]); oh=np.array([[g['res_name']==r for r in t.RES_TYPES] for g in graphs],float)
mp=np.array([t.MODEL_PKA[g['res_name']] for g in graphs]); pk=np.array([extras.get(key(g),{}).get('propka',np.nan) for g in graphs],float)
y=np.array([g['y'] for g in graphs]); off=np.where(np.isnan(pk),mp,pk)
X=np.column_stack([D,oh,np.where(np.isnan(pk),0.0,pk-mp),np.isnan(pk)])
skey=np.array(['%s_%s_%s'%(g['pdb_id'].upper(),g['res_name'],g['res_id']) for g in graphs]); pdb=np.array([g['pdb_id'].upper() for g in graphs])
def keys(f):
    d=pd.read_csv(E/f); return set(d['PDB ID'].astype(str).str.upper()+'_'+d['Res Name'].astype(str).str.upper().str.strip()+'_'+d['Res ID'].astype(str)), set(d['PDB ID'].astype(str).str.upper())
tek,tep=keys('test.csv'); trk,trp=keys('train.csv')
te=np.where(np.isin(skey,list(tek)))[0]
ET=lambda: ExtraTreesRegressor(n_estimators=600,min_samples_leaf=2,max_features=0.4,random_state=42,n_jobs=-1)
rm=lambda a,b: float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
res={}
for name,tr in [('train = pKALM train sites only',np.where(np.isin(skey,list(trk)))[0]),('train = all our sites not in pKALM test',np.where(~np.isin(skey,list(tek)))[0]),('train = our sites from proteins not in pKALM test',np.where(~np.isin(pdb,list(tep)))[0])]:
    p=ET().fit(X[tr],(y-off)[tr]).predict(X[te])+off[te]; res[name]=p
    print('%-50s ntrain %d ntest %d RMSE %.3f MAE %.3f'%(name,len(tr),len(te),rm(p,y[te]),np.mean(np.abs(p-y[te]))))
print('PROPKA3 on same test sites %.3f'%rm(off[te],y[te]))
rn=np.array([graphs[i]['res_name'] for i in te]); print('test counts',pd.Series(rn).value_counts().to_dict(),'test proteins shared with train proteins:',len(tep&trp),'of',len(tep))
o=pd.DataFrame(dict(key=skey[te],rn=rn,y=y[te],propka=off[te])); 
for i,(n,p) in enumerate(res.items()): o['ours_%d'%i]=p
o.to_csv(W/'out/pkalm_split_ours.csv',index=False); print('PKALM_DONE')
