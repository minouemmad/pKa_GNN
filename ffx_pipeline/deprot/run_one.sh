#!/bin/bash
# usage: run_one.sh <PDB_ID> [sites.txt]   per-site AMOEBA/GK end-state energies into $DEPROT_WORK/work/<ID>/deprot.csv
H=$(cd "$(dirname "$0")" && pwd); ID=$1; SITES=${2:+$(readlink -f "$2")}
D=$H/../data/fixed_pdbs_v2/$ID/final
O=${DEPROT_WORK:-$PWD/deprot_work}/work/$ID; mkdir -p $O; cd $O || exit 1
[ -s deprot.csv ] && grep -q 'Script wall clock' run.log 2>/dev/null && { echo "$ID done already"; exit 0; }
rm -f src.pdb* cph.pdb* deprot.csv
cp $D/${ID}_ref.pdb src.pdb; cp $D/${ID}_ref.properties src.properties
ffxc test.SaveAsConstantPhPDB src.pdb > convert.log 2>&1
f=$(ls -t src.pdb_* 2>/dev/null | head -1); [ -z "$f" ] && { echo "$ID convert FAILED"; exit 1; }
mv $f cph.pdb; cp src.properties cph.properties
ffxc $H/DeprotEnergy.groovy cph.pdb deprot.csv $SITES > run.log 2>&1
grep -E 'DeprotEnergy:|Exception|SEVERE|Error' run.log | head -3; echo "$ID $(($(wc -l < deprot.csv)-1)) rows"
