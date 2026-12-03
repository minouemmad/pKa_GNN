"""KaML-CBtree on its own 20 published splits. released : released acid pipelines (run consistently here); released base pipelines do not load consistently under this pycaret retrain  : CatBoost retrained per split from the published features (separate acid / base models, as in the paper)"""
import os, sys, numpy as np, pandas as pd
K=os.path.join(os.environ.get('EXT_PKA', 'ext_pka'), 'KaML/KaML-CBTrees'); os.chdir(K)
from pycaret.regression import load_model
from catboost import CatBoostRegressor
W=os.environ.get('EXT_WORK', 'ext_work') + '/'
num=['com_min_d0_polar','com_min_d1_polar','com_min_d0_nonpolar','com_min_d1_nonpolar','com_min_d0_bb_NH','com_min_d1_bb_NH','com_min_d0_neg_O','com_min_d1_neg_O','com_min_d0_pos_N','com_min_d1_pos_N','com_min_d0_hbond_o','com_min_d1_hbond_o','com_min_d0_hbond_n','com_min_d1_hbond_n','com_min_d0_hbond_h','com_min_d1_hbond_h','com_min_d0_C_SG','com_min_d1_C_SG','com_n_hv_6','com_n_hv_9','com_n_hv_12','com_n_hv_15','com_npolar_5','com_npolar_10','com_npolar_15','com_polar_5','com_polar_10','com_polar_15','DA1','DA2','DD1','DD2','flexibility','n_sc_C','model_pka','buried_ratio']
cat=['rss','rp2ss','rp4ss','rm2ss','rm4ss','group_code']
rm=lambda a,b: float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
def prep(d):
    X=d[num+cat].copy()
    for c in num: X[c]=pd.to_numeric(X[c],errors='coerce')
    for c in cat: X[c]=X[c].astype(str)
    return X
out=[]
for i in range(20):
    t=pd.read_csv('train_test_split/test%d.csv'%i); tr=pd.read_csv('train_test_split/train%d.csv'%i)
    rn=t.Res_Name.str.strip(); base=rn.isin(['HIS','LYS']).values; trb=tr.Res_Name.str.strip().isin(['HIS','LYS']).values
    p=np.full(len(t),np.nan)
    for sel_tr,sel_te in [(~trb,~base),(trb,base)]:
        m=CatBoostRegressor(verbose=0,random_seed=42,thread_count=4,cat_features=cat).fit(prep(tr[sel_tr]),tr.Expt_pKa[sel_tr])
        p[sel_te]=m.predict(prep(t[sel_te]))
    ma=load_model('models/catboost_split%d_acid'%i,verbose=False)
    try: rel=np.asarray(ma.predict(t[[c for c in ma.feature_names_in_ if c!='Expt_pKa']]))
    except Exception as e: rel=np.full(len(t),np.nan)
    rel[base]=np.nan
    d=pd.DataFrame(dict(split=i,key=t.PDB_ID.astype(str).str.upper()+'_'+rn+'_'+t.Res_ID.astype(str),rn=rn,y_kaml=t.Expt_pKa,model_pka=t.model_pka,KaML_retrain=p,KaML_released_acid=rel)); out.append(d)
    a=~base&np.isfinite(rel)
    print('split %2d n=%d | retrained all %.3f | acid only: retrained %.3f released %.3f (n=%d) | base retrained %.3f'%(i,len(d),rm(p,t.Expt_pKa),rm(p[a],t.Expt_pKa[a]) if a.any() else np.nan,rm(rel[a],t.Expt_pKa[a]) if a.any() else np.nan,a.sum(),rm(p[base],t.Expt_pKa[base])),flush=True)
D=pd.concat(out); D.to_csv(W+'out/kaml_pub.csv',index=False)
print('pooled retrained RMSE %.3f MAE %.3f n=%d'%(rm(D.KaML_retrain,D.y_kaml),np.mean(np.abs(D.KaML_retrain-D.y_kaml)),len(D)))
for r in ['ASP','GLU','HIS','LYS','CYS','TYR']: s=D[D.rn==r]; print('  ',r,len(s),'%.2f'%rm(s.KaML_retrain,s.y_kaml))
print('KAML_PUB_DONE',len(D))
