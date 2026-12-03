from pathlib import Path
import pandas as pd, os, sys
P=str(Path(__file__).resolve().parents[1]) + '/'
W=os.environ.get('EXT_WORK', 'ext_work') + '/'
p=pd.read_csv(P+'Graph_pKa/Results_env_genz/et_struct_offpropka/predictions.csv')
p[['PDB_ID','Chain_ID','Residue_Number','Residue_Name','True_pKa','Predicted_pKa','PROPKA_pKa','Baseline_pKa','Cluster','fold']].to_csv(W+'sites.csv',index=False)
ren={'HIE':'HIS','HID':'HIS','HIP':'HIS','HSD':'HIS','HSE':'HIS','CYX':'CYS','CYM':'CYS','CYD':'CYS','ASH':'ASP','GLH':'GLU','LYD':'LYS','TYD':'TYR','MSE':'MET'}
std=set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
n=0
for pid,g in p.groupby('PDB_ID'):
    d=P+'data/fixed_pdbs_v2/%s/'%pid
    f=d+pid+'_pre.pdb'
    if not os.path.exists(f): f=d+pid+'_input.pdb'
    lines={}
    for l in open(f):
        if not l.startswith(('ATOM','HETATM')): continue
        el=l[76:78].strip() or l[12:16].strip()[0]
        if el=='H' or l[12:16].strip().startswith('H'): continue
        rn=ren.get(l[17:20],l[17:20])
        if rn not in std: continue
        l='ATOM  '+l[6:16]+' '+rn+l[20:].rstrip('\n')
        lines.setdefault(l[21],[]).append(l)
    with open(W+'pdb/%s.pdb'%pid,'w') as o:
        for c,ls in lines.items(): o.write('\n'.join(ls)+'\nTER\n')
        o.write('END\n')
    for c in g.Chain_ID.unique():
        if c in lines:
            with open(W+'chain/%s_%s.pdb'%(pid,c),'w') as o: o.write('\n'.join(lines[c])+'\nTER\nEND\n'); n+=1
        else: print('missing chain',pid,c,list(lines))
print('proteins',p.PDB_ID.nunique(),'chain files',n)
