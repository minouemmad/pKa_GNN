"""Environment graphs and PROPKA from PDBFixer structures without FFX (AMOEBA dipole columns are zero).
python 05d_fast_graphs.py --sites manifest.csv --pdb-dir <dir> --out-dir <dir>"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("05d")


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g05b = _load("g05b", "05b_env_graphs.py")
e05c = _load("e05c", "05c_site_extras.py")

CANON = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
         "CYX": "CYS", "CYM": "CYS", "CYD": "CYS", "ASH": "ASP", "GLH": "GLU",
         "LYN": "LYS", "LYD": "LYS", "TYD": "TYR", "MSE": "MET"}


def structure_frame(pdb_path: Path) -> pd.DataFrame:
    """Heavy atoms from *pdb_path*, Amber14 hydrogens and charges → 05b-style atom table."""
    import openmm
    from openmm import unit
    from openmm.app import PDBFile, Modeller, ForceField, NoCutoff

    pdb = PDBFile(str(pdb_path))
    mod = Modeller(pdb.topology, pdb.positions)
    mod.delete([a for a in mod.topology.atoms() if a.element is not None and a.element.symbol == "H"])
    ff = ForceField("amber14-all.xml")
    mod.addHydrogens(ff, pH=7.0)
    system = ff.createSystem(mod.topology, nonbondedMethod=NoCutoff, constraints=None)
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    pos = np.array(mod.positions.value_in_unit(unit.angstrom))
    rows = []
    for a in mod.topology.atoms():
        q = nb.getParticleParameters(a.index)[0].value_in_unit(unit.elementary_charge)
        r = a.residue
        try:
            resseq = int(r.id)
        except ValueError:
            continue
        rows.append(dict(serial=a.index + 1, name=a.name, resname=CANON.get(r.name, r.name),
                         chain=str(r.chain.id), resseq=resseq, icode=(r.insertionCode or "").strip(),
                         x=pos[a.index, 0], y=pos[a.index, 1], z=pos[a.index, 2], Perm_Charge=q))
    df = pd.DataFrame(rows)
    df = df[df.icode == ""].reset_index(drop=True)          # insertion-code residues are not labelled
    for c in ("Perm_DipX", "Perm_DipY", "Perm_DipZ", "Dipole_X", "Dipole_Y", "Dipole_Z"):
        df[c] = 0.0
    names = df.groupby(["chain", "resseq"])["name"].agg(set)
    rn = df.drop_duplicates(["chain", "resseq"]).set_index(["chain", "resseq"])["resname"]

    def prot(key):
        n, r = names[key], rn[key]
        if r == "HIS":
            return float("HD1" in n and "HE2" in n)
        if r == "LYS":
            return float("HZ3" in n)
        if r == "CYS":
            return float("HG" in n)
        if r == "TYR":
            return float("HH" in n)
        if r == "ASP":
            return float("HD2" in n)
        if r == "GLU":
            return float("HE2" in n)
        return np.nan

    pmap = {k: prot(k) for k in names.index}
    df["res_protonated"] = [pmap[(c, s)] for c, s in zip(df.chain, df.resseq)]
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", required=True)
    ap.add_argument("--pdb-dir", required=True, help="<dir>/<ID>/<ID>_pre.pdb or <ID>_input.pdb")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(args.sites, dtype={"chain": str})
    s["pdb_id"] = s.pdb_id.astype(str).str.upper()
    s["res_name"] = s.res_name.astype(str).str.strip().str.upper()
    if args.only:
        s = s[s.pdb_id.isin({o.upper() for o in args.only})]
    graphs, extras, missing = [], {}, []
    for pdb_id, grp in s.groupby("pdb_id"):
        d = Path(args.pdb_dir) / pdb_id
        path = next((p for p in (d / f"{pdb_id}_pre.pdb", d / f"{pdb_id}_input.pdb") if p.exists()), None)
        if path is None:
            log.warning(f"  {pdb_id}: no fixed structure"); missing += [(pdb_id, "no structure")] * len(grp)
            continue
        try:
            df = structure_frame(path)
        except Exception as exc:                               # noqa: BLE001
            log.warning(f"  {pdb_id}: OpenMM failed: {str(exc)[:160]}"); missing += [(pdb_id, "openmm")] * len(grp)
            continue
        pk = e05c.run_propka(df, pdb_id)
        res = df.drop_duplicates(["chain", "resseq"])[["chain", "resseq", "resname"]]
        n0 = len(graphs)
        for r in grp.itertuples(index=False):
            hit = res[(res.chain == str(r.chain)) & (res.resseq == int(r.res_id)) & (res.resname == r.res_name)]
            if hit.empty:
                hit = res[(res.resseq == int(r.res_id)) & (res.resname == r.res_name)]
                if len(hit) != 1:
                    missing.append((pdb_id, f"{r.chain}{r.res_id} {r.res_name} not found")); continue
            chain = str(hit.chain.iloc[0])
            gph = g05b.build_site_graph(df, chain, int(r.res_id), r.res_name)
            if gph is None:
                missing.append((pdb_id, f"{r.chain}{r.res_id} {r.res_name} incomplete")); continue
            gph.update(y=float(r.pka), pdb_id=pdb_id, chain=chain, res_id=int(r.res_id), res_name=r.res_name,
                       pH=float("nan"), pka_phys=float("nan"), label_chain=str(r.chain))
            graphs.append(gph)
            pv = pk.get((chain, int(r.res_id), r.res_name), float("nan"))
            if pv > 50:                      # PROPKA's 99.99 flag for a Cys it treats as disulfide-bonded
                pv = float("nan")
            extras[(pdb_id, chain, int(r.res_id), r.res_name)] = {"propka": pv, "esm": None}
        log.info(f"  {pdb_id}: {len(graphs) - n0}/{len(grp)} sites")
    with open(out / "env_graphs_all.pkl", "wb") as fh:
        pickle.dump({"graphs": graphs, "node_features": g05b.NODE_FEATURES,
                     "graph_features": g05b.GRAPH_FEATURES, "r_env": g05b.R_ENV, "r_edge": g05b.R_EDGE}, fh)
    with open(out / "site_extras.pkl", "wb") as fh:
        pickle.dump(extras, fh)
    pd.DataFrame(missing, columns=["pdb_id", "reason"]).to_csv(out / "missing_sites.csv", index=False)
    npk = sum(v["propka"] == v["propka"] for v in extras.values())
    log.info(f"{len(graphs)} of {len(s)} sites → {out}  (PROPKA values {npk}; missing {len(missing)})")


if __name__ == "__main__":
    main()
