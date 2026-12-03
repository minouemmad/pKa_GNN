"""Our descriptors (fast build) on KaML's full PDB-structure dataset."""
import os
import sys, pickle, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
P=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(P))
from cv_common import make_folds
def imp(n,f):
    s=importlib.util.spec_from_file_location(n,P/f); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
t=imp('t7c','07c_train_trees.py'); t07=imp('t07','07_train.py')
W=Path(os.environ.get('EXT_WORK', 'ext_work')); K=Path(os.environ.get('EXT_PKA', 'ext_pka')) / 'KaML/KaML-CBTrees/train_test_split'
ET=lambda: ExtraTreesRegressor(n_estimators=600,min_samples_leaf=2,max_features=0.4,random_state=42,n_jobs=-1)
rm=lambda a,b: float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
four=['ASP','GLU','HIS','LYS']
def load(d):
    graphs=pickle.load(open(P/'Graph_pKa'/d/'env_graphs_all.pkl','rb'))['graphs']; extras=pickle.load(open(P/'Graph_pKa'/d/'site_extras.pkl','rb'))
    key=lambda g:(g['pdb_id'],g['chain'],g['res_id'],g['res_name'])
    D=np.stack([t.descriptors(g)[0] for g in graphs]); oh=np.array([[g['res_name']==r for r in t.RES_TYPES] for g in graphs],float)
    mp=np.array([t.MODEL_PKA[g['res_name']] for g in graphs]); pk=np.array([extras.get(key(g),{}).get('propka',np.nan) for g in graphs],float)
    y=np.array([g['y'] for g in graphs]); off=np.where(np.isnan(pk),mp,pk)
    X=np.column_stack([D,oh,np.where(np.isnan(pk),0.0,pk-mp),np.isnan(pk)])
    return graphs,X,y,off,mp
def report(d,cols,title):
    print('\n'+title)
    for lab,m in [('all six',d.rn.notna()),('Asp/Glu/His/Lys',d.rn.isin(four))]+[(r,d.rn==r) for r in t.RES_TYPES]:
        s=d[m]
        if len(s): print('  %-16s n=%5d  '%(lab,len(s))+'  '.join('%s %.3f'%(c,rm(s[c],s.y)) for c in cols),flush=True)
# KaML dataset
G,X,y,off,mp=load('Features_fast_kaml')
ck=np.array(['%s_%s_%s_%s'%(g['pdb_id'],g.get('label_chain',g['chain']),g['res_name'],g['res_id']) for g in G])
rn=np.array([g['res_name'] for g in G])
num=['com_min_d0_polar','com_min_d1_polar','com_min_d0_nonpolar','com_min_d1_nonpolar','com_min_d0_bb_NH','com_min_d1_bb_NH','com_min_d0_neg_O','com_min_d1_neg_O','com_min_d0_pos_N','com_min_d1_pos_N','com_min_d0_hbond_o','com_min_d1_hbond_o','com_min_d0_hbond_n','com_min_d1_hbond_n','com_min_d0_hbond_h','com_min_d1_hbond_h','com_min_d0_C_SG','com_min_d1_C_SG','com_n_hv_6','com_n_hv_9','com_n_hv_12','com_n_hv_15','com_npolar_5','com_npolar_10','com_npolar_15','com_polar_5','com_polar_10','com_polar_15','DA1','DA2','DD1','DD2','flexibility','n_sc_C','model_pka','buried_ratio','metal']
cat=['rss','rp2ss','rp4ss','rm2ss','rm4ss','charge','group_code']
def rd(f):
    d=pd.read_csv(f,keep_default_na=False); d['PDB_ID']=d.PDB_ID.astype(str).str.upper()
    d['ck']=d.PDB_ID+'_'+d.Chain.astype(str).str.strip()+'_'+d.Res_Name.str.strip()+'_'+d.Res_ID.astype(str)
    d['key']=d.PDB_ID+'_'+d.Res_Name.str.strip()+'_'+d.Res_ID.astype(str); return d
full=pd.concat([rd(K/'train0.csv'),rd(K/'test0.csv')]).drop_duplicates('ck').reset_index(drop=True)
codes={c:{v:i for i,v in enumerate(sorted(full[c].astype(str).unique()))} for c in cat}
XKall=np.column_stack([full[num].apply(pd.to_numeric,errors='coerce').fillna(999).values]+[full[c].astype(str).map(codes[c]).fillna(-1).values for c in cat])
kidx={k:i for i,k in enumerate(full.ck)}
assert all(k in kidx for k in ck), 'site key not in KaML table'
ki=np.array([kidx[k] for k in ck]); XK=XKall[ki]; uni=full.Uniprot_ID.astype(str).str.split('-').str[0].values[ki]
print('KaML PDB-structure sites',int((full.PDB_ID.str.len()==4).sum()),'| built',len(G),'| proteins',len(set(g['pdb_id'] for g in G)),'| UniProt groups',len(set(uni)),'| label check max|y-KaML|',float(np.abs(pd.to_numeric(full.Expt_pKa).values[ki]-y).max()))
pub=pd.read_csv(W/'out/kaml_pub.csv'); 
# A
rows=[]
for i in range(20):
    te_d=rd(K/('test%d.csv'%i)); tr_d=rd(K/('train%d.csv'%i))
    te=np.where(np.isin(ck,te_d.ck))[0]; tr=np.where(np.isin(ck,tr_d.ck))[0]
    p1=ET().fit(X[tr],(y-off)[tr]).predict(X[te])+off[te]
    Xb=np.column_stack([X,XK]); p2=ET().fit(Xb[tr],(y-off)[tr]).predict(Xb[te])+off[te]
    kp=pub[pub.split==i].drop_duplicates('key').set_index('key').KaML_retrain
    kk=np.array(['%s_%s_%s'%(G[j]['pdb_id'],G[j]['res_name'],G[j]['res_id']) for j in te])
    for j,ii in enumerate(te): rows.append(dict(split=i,ck=ck[ii],rn=rn[ii],y=y[ii],PROPKA3=off[ii],Ours=p1[j],Ours_plus_KaMLfeat=p2[j],KaML_CatBoost=kp.get(kk[j],np.nan)))
    print('split %2d train %d test %d (KaML test %d) ours %.3f'%(i,len(tr),len(te),len(te_d),rm(p1,y[te])),flush=True)
A=pd.DataFrame(rows); A.to_csv(W/'out/kaml_full_A.csv',index=False); A=A.dropna()
report(A,['PROPKA3','Ours','Ours_plus_KaMLfeat','KaML_CatBoost'],'A: KaML 20 splits pooled, identical rows (%d rows, %d unique sites)'%(len(A),A.ck.nunique()))
# B
gkf=GroupKFold(n_splits=10); B=pd.DataFrame(dict(ck=ck,rn=rn,y=y,PROPKA3=off,uniprot=uni,fold=-1))
for c in ['Ours','KaMLfeat_ET','KaMLfeat_offPROPKA_ET','Ours_plus_KaMLfeat']: B[c]=np.nan
oh=X[:,-8:-2]; Xk2=np.column_stack([XK,oh,X[:,-2:]]); Xb=np.column_stack([X,XK])
for f,(tr,te) in enumerate(gkf.split(X,y,uni)):
    B.loc[te,'fold']=f
    B.loc[te,'Ours']=ET().fit(X[tr],(y-off)[tr]).predict(X[te])+off[te]
    B.loc[te,'KaMLfeat_ET']=ET().fit(XK[tr],(y-mp)[tr]).predict(XK[te])+mp[te]
    B.loc[te,'KaMLfeat_offPROPKA_ET']=ET().fit(Xk2[tr],(y-off)[tr]).predict(Xk2[te])+off[te]
    B.loc[te,'Ours_plus_KaMLfeat']=ET().fit(Xb[tr],(y-off)[tr]).predict(Xb[te])+off[te]
B.to_csv(W/'out/kaml_full_B.csv',index=False)
report(B,['PROPKA3','Ours','KaMLfeat_ET','KaMLfeat_offPROPKA_ET','Ours_plus_KaMLfeat'],'B: 10-fold grouped by UniProt accession, %d sites'%len(B))
# C
G2,X2,y2,off2,mp2=load('Features_fast_pkadr')
cl=t07._seq30_clusters(P.parent/'data/manifest.csv'); groups=[cl.get(g['pdb_id'],g['pdb_id']) for g in G2]
p=np.full(len(y2),np.nan)
for itr,iva,ite in make_folds(groups,10,42,0.15):
    tr=np.concatenate([itr,iva]); p[ite]=ET().fit(X2[tr],(y2-off2)[tr]).predict(X2[ite])+off2[ite]
C=pd.DataFrame(dict(PDB_ID=[g['pdb_id'] for g in G2],Chain_ID=[g['chain'] for g in G2],Residue_Number=[g['res_id'] for g in G2],rn=[g['res_name'] for g in G2],y=y2,PROPKA3_fast=off2,Ours_fast=p))
am=pd.read_csv(W/'sites.csv').rename(columns={'Predicted_pKa':'Ours_AMOEBA','PROPKA_pKa':'PROPKA3_AMOEBAstruct'})
C=C.merge(am[['PDB_ID','Chain_ID','Residue_Number','Ours_AMOEBA','PROPKA3_AMOEBAstruct']],on=['PDB_ID','Chain_ID','Residue_Number'],how='inner'); C.to_csv(W/'out/kaml_full_C.csv',index=False)
report(C,['PROPKA3_fast','PROPKA3_AMOEBAstruct','Ours_fast','Ours_AMOEBA'],'C: PKAD-R sites, seq30 folds, fast vs AMOEBA build (%d sites)'%len(C))
print('FULL_DONE')
