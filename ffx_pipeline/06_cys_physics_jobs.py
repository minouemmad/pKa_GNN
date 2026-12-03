"""Cysteine-only two-state AMOEBA/GK physics feature."""
import os
import argparse
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parent
OUT = P / "data/cys_physics"
FFX = os.environ.get("FFXC", "ffxc")
ENV = os.environ.get("PKA_ENV", "/dev/null")

JOB = """#!/bin/bash
#$ -N cysphys
#$ -q all.q
#$ -pe smp {nt}
#$ -l h_rt={wall}
#$ -r y
#$ -j y
#$ -o {out}/logs/cysphys.$TASK_ID.log
#$ -S /bin/bash
#$ -tc {tc}
set -u
source {env}
export FFX_MEMORY={mem}
line=$(sed -n "${{SGE_TASK_ID}}p" {out}/tasks.txt)
set -- $line
ID=$1; shift
D={pdbdir}/$ID
mkdir -p $D/mbcys
while [ $# -ge 2 ]; do
  CH=$1; NUM=$2; shift 2
  W=$D/mbcys/c_${{CH}}${{NUM}}
  mkdir -p $W; cd $W
  [ -s mc_pka.csv ] && continue
  cp $D/${{ID}}_input.pdb_2 $ID.pdb; cp $D/titrate.properties ffx.properties
  echo "=== $ID $CH$NUM $(date) on $(hostname)"
  {ffx} ManyBody -Dpj.nt={nt} --tR --pH 7.0 --kPH 0.0 --lR ${{CH}}${{NUM}} $ID.pdb -Dkey=ffx.properties > mb.log 2>&1 || {{ echo "ManyBody failed"; tail -3 mb.log; continue; }}
  OMP_NUM_THREADS=1 python {pipe}/04c_mc_titration.py --restart $ID.restart --log mb.log --lr ${{CH}}${{NUM}} --ph-ref 7 --pdb-id $ID --out mc_pka.csv
  echo "=== done $ID $CH$NUM $(date)"
done
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--wall", default="06:00:00")
    ap.add_argument("--tc", type=int, default=6)
    a = ap.parse_args()
    pdbdir = P / "data/fixed_pdbs_v2"
    m = pd.read_csv(P.parent / "data/manifest.csv")
    m = m[m.res_name.str.strip().str.upper() == "CYS"].copy()
    m["pdb_id"] = m.pdb_id.astype(str).str.upper()
    rows = []
    for pid, g in m.groupby("pdb_id"):
        d = pdbdir / pid
        if not (d / f"{pid}_input.pdb_2").exists() or not (d / "final/DONE").exists():
            continue
        sites = sorted({(str(r.chain).strip() or "A", int(r.res_id)) for r in g.itertuples()})
        rows.append(f"{pid} " + " ".join(f"{c} {n}" for c, n in sites))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "tasks.txt").write_text("\n".join(rows) + "\n")
    (OUT / "cys_array.job").write_text(JOB.format(nt=a.threads, wall=a.wall, out=OUT, tc=a.tc, env=ENV, mem="10G",
                                                  pdbdir=pdbdir, ffx=FFX, pipe=P))
    print(f"{len(rows)} proteins, {sum(len(r.split()) // 2 for r in rows)} Cys sites -> {OUT}")


if __name__ == "__main__":
    main()
