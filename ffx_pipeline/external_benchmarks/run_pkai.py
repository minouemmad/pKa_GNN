import sys, os, pandas as pd
SP=os.path.join(os.environ.get('EXT_PKA', 'ext_pka'), 'venv/lib/python3.11/site-packages/pkai'); sys.path.insert(0,SP)
from pKAI import pKAI
W=os.environ.get('EXT_WORK', 'ext_work') + '/'
s=pd.read_csv(W+'sites.csv'); rows=[]
for pid in sorted(s.PDB_ID.unique()):
    for mdl in ['pKAI','pKAI+']:
        try:
            sys.stdout=open(os.devnull,'w'); pks=pKAI(W+'pdb/%s.pdb'%pid,model_name=mdl); sys.stdout=sys.__stdout__
            for ch,num,rn,pk in pks: rows.append(dict(PDB_ID=pid,Chain_ID=ch,Residue_Number=int(num),rn=rn,model=mdl,pred=float(pk)))
        except Exception as e:
            sys.stdout=sys.__stdout__; print('FAIL',pid,mdl,repr(e)[:200],flush=True)
    print(pid,len(rows),flush=True)
d=pd.DataFrame(rows).pivot_table(index=['PDB_ID','Chain_ID','Residue_Number','rn'],columns='model',values='pred').reset_index()
d.to_csv(W+'out/pkai.csv',index=False); print('PKAI_DONE',len(d))
