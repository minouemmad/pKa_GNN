"""Shared helpers for the cysteine experiments: thiolate-environment descriptors, ablations, bootstrap."""
import numpy as np

C, N, O, S, H, BB, TGT, GRP, PROT = range(9)
AA0 = 9
AA = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
QP, MUP, MUI, MUPR, MUIR, INVD, PHIQ = range(29, 36)
GEO_NAMES = ["bbN_3.6", "bbN_4.5", "bbN_6", "bbO_6", "helix_dip_6", "sc_polar_3.6", "sc_negO_4.5", "arom_C_5", "otherS_4"]


def geo_features(g):
    """Environment of the titratable group, from the 05b graph (positions are relative to the group centre)."""
    x, pos = g["x"], g["pos"]
    d = np.linalg.norm(pos, axis=1)
    env = (x[:, TGT] == 0) & (x[:, H] == 0)
    aa = lambda names: np.isin(np.argmax(x[:, AA0:AA0 + 20], axis=1), [AA.index(n) for n in names])
    bb, sc = x[:, BB] == 1, x[:, BB] == 0
    bbN = env & bb & (x[:, N] == 1)
    bbO = env & bb & (x[:, O] == 1)
    f = [(bbN & (d < 3.6)).sum(), (bbN & (d < 4.5)).sum(), (bbN & (d < 6)).sum(), (bbO & (d < 6)).sum()]
    f.append(f[2] - f[3])
    f.append((env & sc & ((x[:, N] == 1) | (x[:, O] == 1)) & ~aa(["ASP", "GLU"]) & (d < 3.6)).sum())
    f.append((env & sc & (x[:, O] == 1) & aa(["ASP", "GLU"]) & (d < 4.5)).sum())
    f.append((env & sc & (x[:, C] == 1) & aa(["PHE", "TYR", "TRP", "HIS"]) & (d < 5)).sum())
    f.append((env & (x[:, S] == 1) & (d < 4)).sum())
    return np.asarray(f, float)


def ablate(g, mode):
    """Return a copy of graph g with AMOEBA electrostatic information removed. no_induced: induced dipoles; no_dipoles: + permanent dipoles; no_electrostatics: + permanent charges / potentials."""
    if mode == "full":
        return g
    h = dict(g)
    x = g["x"].copy()
    gf = np.array(g["graph_feat"], float)
    zero = {"no_induced": [MUI, MUIR], "no_dipoles": [MUI, MUIR, MUP, MUPR],
            "no_electrostatics": [MUI, MUIR, MUP, MUPR, QP, PHIQ]}[mode]
    x[:, zero] = 0.0
    gf[2] = 0.0                                   # induced-dipole potential
    if mode in ("no_dipoles", "no_electrostatics"):
        gf[1] = 0.0                               # permanent-dipole potential
    if mode == "no_electrostatics":
        gf[0] = 0.0                               # charge potential
        gf[13] = 0.0                              # long-range charge potential 10-20 A
    gf[3] = gf[0] + gf[1] + gf[2]
    h["x"], h["graph_feat"] = x, gf
    return h


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def boot(e, B=2000, seed=0):
    """95% interval of RMSE over resampled sites; e = errors."""
    rng = np.random.default_rng(seed)
    e = np.asarray(e, float)
    r = [np.sqrt(np.mean(e[i] ** 2)) for i in (rng.integers(0, len(e), len(e)) for _ in range(B))]
    return np.percentile(r, [2.5, 97.5])


def boot_diff(e1, e2, B=2000, seed=0):
    """RMSE(e1) - RMSE(e2), paired over sites, with 95% interval."""
    rng = np.random.default_rng(seed)
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = [np.sqrt(np.mean(e1[i] ** 2)) - np.sqrt(np.mean(e2[i] ** 2)) for i in (rng.integers(0, len(e1), len(e1)) for _ in range(B))]
    return rmse(e1, 0) - rmse(e2, 0), np.percentile(d, [2.5, 97.5])
