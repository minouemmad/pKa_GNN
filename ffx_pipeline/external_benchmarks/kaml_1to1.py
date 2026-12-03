"""Like-for-like: our descriptors vs KaML-CBtree's published features, same residues, same splits."""
import os
import sys, pickle, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
P=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(P))
from cv_common import make_folds
spec=importlib.util.spec_from_file_location('t7c',P/'07c_train_trees.py'); t=importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
spec=importlib.util.spec_from_file_location('t07',P/'07_train.py'); t07=importlib.util.module_from_spec(spec); spec.loader.exec_module(t07)
W=Path(os.environ.get('EXT_WORK', 'ext_work')); K=Path(os.environ.get('EXT_PKA', 'ext_pka')) / 'KaML/KaML-CBTrees/train_test_split'
F=P/'Graph_pKa/Features_env_genz'
graphs=[g for g in pickle.load(open(F/'env_graphs_all.pkl','rb'))['graphs'] if g['y']==g['y']]
extras=pickle.load(open(F/'site_extras.pkl','rb'))
key=lambda g:(g['pdb_id'],g['chain'],g['res_id'],g['res_name'])
D=np.stack([t.descriptors(g)[0] for g in graphs])
oh=np.array([[g['res_name']==r for r in t.RES_TYPES] for g in graphs],float)
mp=np.array([t.MODEL_PKA[g['res_name']] for g in graphs])
pk=np.array([extras.get(key(g),{}).get('propka',np.nan) for g in graphs],float)
y=np.array([g['y'] for g in graphs]); off=np.where(np.isnan(pk),mp,pk)
Xo=np.column_stack([D,oh,np.where(np.isnan(pk),0.0,pk-mp),np.isnan(pk)])
skey=np.array(['%s_%s_%s'%(g['pdb_id'].upper(),g['res_name'],g['res_id']) for g in graphs])
num=['com_min_d0_polar','com_min_d1_polar','com_min_d0_nonpolar','com_min_d1_nonpolar','com_min_d0_bb_NH','com_min_d1_bb_NH','com_min_d0_neg_O','com_min_d1_neg_O','com_min_d0_pos_N','com_min_d1_pos_N','com_min_d0_hbond_o','com_min_d1_hbond_o','com_min_d0_hbond_n','com_min_d1_hbond_n','com_min_d0_hbond_h','com_min_d1_hbond_h','com_min_d0_C_SG','com_min_d1_C_SG','com_n_hv_6','com_n_hv_9','com_n_hv_12','com_n_hv_15','com_npolar_5','com_npolar_10','com_npolar_15','com_polar_5','com_polar_10','com_polar_15','DA1','DA2','DD1','DD2','flexibility','n_sc_C','model_pka','buried_ratio','metal']
cat=['rss','rp2ss','rp4ss','rm2ss','rm4ss','charge','group_code']
def rd(f):
    d=pd.read_csv(f,keep_default_na=False); d['key']=d.PDB_ID.astype(str).str.upper()+'_'+d.Res_Name.str.strip()+'_'+d.Res_ID.astype(str); return d
full=pd.concat([rd(K/'train0.csv'),rd(K/'test0.csv')]).drop_duplicates('key').reset_index(drop=True)
for c in num: full[c]=pd.to_numeric(full[c],errors='coerce').fillna(999)
codes={c:{v:i for i,v in enumerate(sorted(full[c].astype(str).unique()))} for c in cat}
def kx(d): return np.column_stack([d[num].apply(pd.to_numeric,errors='coerce').fillna(999).values]+[d[c].astype(str).map(codes[c]).fillna(-1).values for c in cat])
full['y']=pd.to_numeric(full.Expt_pKa); full['mp']=pd.to_numeric(full.model_pka)
XK=kx(full); kidx={k:i for i,k in enumerate(full.key)}
has=np.array([k in kidx for k in skey]); ki=np.array([kidx.get(k,-1) for k in skey])
print('our sites',len(y),'matched to KaML',has.sum(),'| label disagreement >0.05:',int((np.abs(full.y.values[ki[has]]-y[has])>0.05).sum()),flush=True)
ET=lambda: ExtraTreesRegressor(n_estimators=600,min_samples_leaf=2,max_features=0.4,random_state=42,n_jobs=-1)
rm=lambda a,b: float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
rec=pd.DataFrame(dict(key=skey,PDB_ID=[g['pdb_id'] for g in graphs],rn=[g['res_name'] for g in graphs],Residue_Number=[g['res_id'] for g in graphs],y=y,propka=off,in_kaml=has))
# A: our protocol (seq30 folds), matched sites only
cl=t07._seq30_clusters(P.parent/'data/manifest.csv'); idx=np.where(has)[0]
groups=[cl.get(graphs[i]['pdb_id'],graphs[i]['pdb_id']) for i in idx]
A={n:np.full(len(y),np.nan) for n in ['A_ours','A_kamlfeat','A_kamlfeat_offpropka','A_both']}
XKs=XK[ki]
for itr,iva,ite in make_folds(groups,10,42,0.15):
    tr=idx[np.concatenate([itr,iva])]; te=idx[ite]
    A['A_ours'][te]=ET().fit(Xo[tr],(y-off)[tr]).predict(Xo[te])+off[te]
    A['A_kamlfeat'][te]=ET().fit(XKs[tr],(y-mp)[tr]).predict(XKs[te])+mp[te]
    Xk2=np.column_stack([XKs,oh,Xo[:,-2:]]); A['A_kamlfeat_offpropka'][te]=ET().fit(Xk2[tr],(y-off)[tr]).predict(Xk2[te])+off[te]
    Xb=np.column_stack([Xo,XKs]); A['A_both'][te]=ET().fit(Xb[tr],(y-off)[tr]).predict(Xb[te])+off[te]
for n,v in A.items(): rec[n]=v
m=has
print('--- A: seq30 10-fold on',m.sum(),'matched sites'); print('  PROPKA3 %.3f'%rm(off[m],y[m]))
for n,v in A.items(): print('  %-22s RMSE %.3f MAE %.3f'%(n,rm(v[m],y[m]),np.mean(np.abs(v[m]-y[m]))))
for r in t.RES_TYPES:
    mm=m&(rec.rn.values==r); print('   ',r,mm.sum(),' '.join('%s %.2f'%(n,rm(v[mm],y[mm])) for n,v in A.items()),'propka %.2f'%rm(off[mm],y[mm]))
# B: KaML's 20 splits
rows=[]
for i in range(20):
    te_d=rd(K/('test%d.csv'%i)); tr_d=rd(K/('train%d.csv'%i)); tk=set(te_d.key)
    te=np.where(np.isin(skey,list(tk)))[0]
    if not len(te): continue
    tr=np.where(~np.isin(skey,list(tk)))[0]
    p_ours=ET().fit(Xo[tr],(y-off)[tr]).predict(Xo[te])+off[te]
    trs=np.where(np.isin(skey,list(set(tr_d.key))))[0]
    p_ours_sub=ET().fit(Xo[trs],(y-off)[trs]).predict(Xo[te])+off[te]
    ytr=pd.to_numeric(tr_d.Expt_pKa).values; mtr=pd.to_numeric(tr_d.model_pka).values
    mk=ET().fit(kx(tr_d),ytr-mtr); p_k=mk.predict(XK[ki[te]])+mp[te]
    allte=mk.predict(kx(te_d))+pd.to_numeric(te_d.model_pka).values
    print('split %2d: test sites ours %3d / KaML %3d | ours %.3f ours(train subset) %.3f ET-on-KaML-feats %.3f propka %.3f | ET-on-KaML-feats full test %.3f'%(i,len(te),len(te_d),rm(p_ours,y[te]),rm(p_ours_sub,y[te]),rm(p_k,y[te]),rm(off[te],y[te]),rm(allte,pd.to_numeric(te_d.Expt_pKa).values)),flush=True)
    for j,ii in enumerate(te): rows.append(dict(split=i,key=skey[ii],rn=rec.rn[ii],y=y[ii],propka=off[ii],B_ours=p_ours[j],B_ours_sub=p_ours_sub[j],B_kamlfeat_ET=p_k[j]))
B=pd.DataFrame(rows); B.to_csv(W/'out/kaml_splits_ours.csv',index=False); rec.to_csv(W/'out/kaml_seq30_ours.csv',index=False)
print('--- B pooled over 20 KaML splits, n=%d (unique sites %d)'%(len(B),B.key.nunique()))
for c in ['propka','B_ours','B_ours_sub','B_kamlfeat_ET']: print('  %-16s RMSE %.3f MAE %.3f'%(c,rm(B[c],B.y),np.mean(np.abs(B[c]-B.y))))
print('ONE2ONE_DONE')
