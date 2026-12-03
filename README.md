# pKa_GNN

Prediction of experimental protein pKa values (Asp, Glu, His, Lys, Cys, Tyr) from structures prepared and
characterised with the polarizable AMOEBA force field in Force Field X.

## Models

**EnvPaiNN** (`ffx_pipeline/07b_train_env.py`), an E(3)-equivariant graph neural network:

- **Graph** (`05b_env_graphs.py`): all atoms within 10 Å of the titratable group, 4.5 Å radius edges,
  coordinates in the residue backbone frame. Node scalars: element, amino-acid type, backbone/target flags,
  protonation state, AMOEBA permanent charge, permanent and induced dipole magnitudes and radial components.
  Node vectors: AMOEBA permanent and induced dipoles. Site features: electrostatic potential at the titratable
  group (charge, permanent-dipole and induced-dipole terms), atom counts and burial terms to 20 Å.
- **Network**: 3 PaiNN message/update layers [1] (64 channels, 16 radial basis functions), mean-pooled over the
  titrating residue's atoms, concatenated with the site features, MLP head.
- **Target**: Δ-learning of pKa − offset, where the offset is the PROPKA3 [2] pKa or the model-compound pKa.
- **Options**: PROPKA3 shift as an input feature; pretraining on PROPKA3 shifts of all titratable sites in the
  training proteins before fine-tuning on experiment; ESM-2 (650M) [3] residue embedding. These follow
  strategies used in pKAI+ [4], DeepKa [5], KaML [6] and pKALM [7].

**Tree models** (`ffx_pipeline/07c_train_trees.py`): ExtraTrees [8] and HistGradientBoosting [9, 10] on
per-site descriptors derived from the same AMOEBA environment graphs, with the same offsets, optional PROPKA3
shift and ESM-2 PCA features.

Structures and AMOEBA electrostatics come from Force Field X [11] with AMOEBA-bio-2018 [12, 13] and generalized
Kirkwood implicit solvent [14]. Experimental pKa labels are from PKAD-R [15]. The original residue-only graph
models are archived in `Graph_pKa_archive/` [16].

## Layout

Numbered scripts in `ffx_pipeline/` run in order; run them from `ffx_pipeline/` unless their usage says otherwise.

| Step | Script |
|---|---|
| Labels and structures | `01_parse_and_download.py`, `01b_extend_manifest.py`, `02_fix_structures.py` |
| AMOEBA minimization and titration physics | `03c_genz_pka_jobs.py` (`03_run_ffx_minimize.py` is superseded), `04_organize_ffx_output.py`, `04b_parse_genz.py`, `04c_mc_titration.py`, `06_cys_physics_jobs.py` |
| Features | `05_prepare_features.py`, `05b_env_graphs.py`, `05c_site_extras.py`, `05d_fast_graphs.py` (no FFX) |
| Models and scores | `07b_train_env.py`, `07c_train_trees.py`, `08_aggregate.py`, `cv_common.py`, `run_propka_baseline.py`, `run_pkai_baseline.py` |
| Earlier GAT workflow | `06_create_datasets.py`, `07_train.py`, `08_grid_search*.py`, `09_feature_analysis.py`, `10_*.py`, `ablat*.py`, `analyze_ablation_grid.py`, `run_ablation_sweep.py` |

| Directory | Contents |
|---|---|
| `ffx_pipeline/external_benchmarks/` | Comparisons on KaML, pKALM and PKAI data; cysteine ablations |
| `ffx_pipeline/deprot/` | Per-site AMOEBA/GK protonation energies and their test as model features |
| `ffx_pipeline/analysis/` | Error by burial |
| `ffx_pipeline/cphmd/` | AMOEBA constant-pH MD setup and equilibration (work in progress; production not yet included) |
| `tinker_pipeline/` | Tinker/AMOEBA replication of [16] |

`cphmd/` needs a Force Field X build with constant-pH support and, for each protein, a `<ID>_solv.key`
(force field, titration biases, `pH.Windows`), which is not included here.

## Benchmark

566 residues from 139 PKAD-R proteins. 10-fold cross-validation grouped by PKAD-R >30% sequence-identity
clusters (`cv_common.py`); every model uses the same folds, and GNNs early-stop on an inner validation split
of the training folds. Values are RMSE in pKa units pooled over test folds. Full table:
`ffx_pipeline/Graph_pKa/Results_env/summary.csv`.

| Model | All (566) | Asp (175) | Glu (190) | His (89) | Lys (66) | Cys (27) | Tyr (19) |
|---|---|---|---|---|---|---|---|
| Residue-type mean of training folds | 1.54 | 1.71 | 1.20 | 1.20 | 1.88 | 2.46 | 1.17 |
| Model-compound pKa | 1.54 | 1.62 | 1.17 | 1.17 | 1.73 | 3.23 | 1.13 |
| PROPKA3 [2] | 1.21 | 0.99 | 0.92 | 1.11 | 1.00 | 3.18 | 1.63 |
| EnvPaiNN, model-compound offset | 1.47 | 1.60 | 1.14 | 1.15 | 1.82 | 2.50 | 1.32 |
| EnvPaiNN + ESM-2 + PROPKA3 feature | 1.36 | 1.50 | 1.10 | 1.09 | 1.55 | 2.28 | 1.05 |
| EnvPaiNN + ESM-2 + PROPKA3 feature, pretrained | 1.18 | 1.14 | 0.92 | 0.96 | 1.23 | 2.58 | 1.31 |
| EnvPaiNN, PROPKA3 offset | 1.14 | 1.03 | 0.95 | 1.12 | 0.81 | 2.59 | 1.56 |
| EnvPaiNN, PROPKA3 offset, pretrained | 1.11 | 1.01 | 0.88 | 1.15 | 0.84 | 2.39 | 1.59 |
| EnvPaiNN, hybrid offset | 1.14 | 1.06 | 0.89 | 1.20 | 0.94 | 2.57 | 1.25 |
| ExtraTrees, PROPKA3 offset | 1.03 | 0.93 | 0.80 | 1.16 | 0.94 | 1.94 | 1.53 |
| ExtraTrees, PROPKA3 offset, no structure descriptors | 1.06 | 0.93 | 0.86 | 1.14 | 1.02 | 2.19 | 1.33 |
| ExtraTrees, hybrid offset + ESM-2 | 1.06 | 0.91 | 0.79 | 1.19 | 0.99 | 2.38 | 1.17 |
| HistGradientBoosting, hybrid offset + ESM-2 | 1.02 | 0.88 | 0.82 | 1.10 | 1.02 | 2.20 | 1.06 |
| Mean of ExtraTrees and pretrained EnvPaiNN (PROPKA3 offset) | 1.03 | 0.93 | 0.81 | 1.13 | 0.85 | 2.07 | 1.55 |

Model-compound pKa values: Asp 3.94, Glu 4.4, His 6.6, Lys 10.4, Cys 8.55, Tyr 10.07. Hybrid offset: PROPKA3 pKa
for Asp/Glu/His/Lys, model-compound pKa for Cys/Tyr.

## References

1. Schütt, K. T.; Unke, O. T.; Gastegger, M. Equivariant message passing for the prediction of tensorial
   properties and molecular spectra. *Proc. 38th ICML*, PMLR 139, 9377–9388 (2021).
2. Olsson, M. H. M.; Søndergaard, C. R.; Rostkowski, M.; Jensen, J. H. PROPKA3: Consistent treatment of
   internal and surface residues in empirical pKa predictions. *J. Chem. Theory Comput.* 7, 525–537 (2011).
3. Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure with a language model.
   *Science* 379, 1123–1130 (2023).
4. Reis, P. B. P. S.; Bertolini, M.; Montanari, F.; Rocchia, W.; Machuqueiro, M.; Clevert, D.-A. A fast and
   interpretable deep learning approach for accurate electrostatics-driven pKa predictions in proteins.
   *J. Chem. Theory Comput.* 18, 5068–5078 (2022).
5. Cai, Z.; Luo, F.; Wang, Y.; Li, E.; Huang, Y. Protein pKa prediction with machine learning.
   *ACS Omega* 6, 34823–34831 (2021). doi:10.1021/acsomega.1c05440
6. Shen, M.; Kortzak, D.; Ambrozak, S.; Bhatnagar, S.; Buchanan, I.; Liu, R.; Shen, J. KaMLs for predicting
   protein pKa values and ionization states: Are trees all you need? *bioRxiv* (2024).
   doi:10.1101/2024.11.09.622800
7. Xu, S.; Onoda, A. Accurate and rapid prediction of protein pKa: Protein language models reveal the
   sequence–pKa relationship. *J. Chem. Theory Comput.* 21, 3752–3764 (2025).
8. Geurts, P.; Ernst, D.; Wehenkel, L. Extremely randomized trees. *Mach. Learn.* 63, 3–42 (2006).
9. Pedregosa, F. et al. Scikit-learn: Machine learning in Python. *J. Mach. Learn. Res.* 12, 2825–2830 (2011).
10. Ke, G. et al. LightGBM: A highly efficient gradient boosting decision tree. *Adv. Neural Inf. Process.
    Syst.* 30 (2017).
11. Gogal, R. A. et al. Force Field X: A computational microscope to study genetic variation and organic
    crystals using theory and experiment. *J. Chem. Phys.* 161, 012501 (2024). doi:10.1063/5.0214652
12. Shi, Y.; Xia, Z.; Zhang, J.; Best, R.; Wu, C.; Ponder, J. W.; Ren, P. Polarizable atomic multipole-based
    AMOEBA force field for proteins. *J. Chem. Theory Comput.* 9, 4046–4063 (2013).
13. Zhang, C. et al. AMOEBA polarizable atomic multipole force field for nucleic acids.
    *J. Chem. Theory Comput.* 14, 2084–2108 (2018).
14. Corrigan, R. A.; Thiel, A. C.; Lynn, J. R.; Casavant, T. L.; Ren, P.; Ponder, J. W.; Schnieders, M. J.
    A generalized Kirkwood implicit solvent for the polarizable AMOEBA protein model. *J. Chem. Phys.* 159,
    054102 (2023). doi:10.1063/5.0158914
15. Chen, A. Y.; Panday, S. K.; Ri, K.; Alexov, E.; Brooks, B. R.; Damjanovic, A. PKAD-R: Curated, redesigned
    and expanded database of experimental pKa values in proteins. *J. Comput. Biophys. Chem.* 24, 1189–1203
    (2025). doi:10.1142/S2737416525500164
16. Song, Z.; Wang, R.; Jiao, X.; Huang, Z. Graph-based deep learning models for predicting pKa values of
    protein-ionizable residues via physically inspired feature engineering. *J. Chem. Inf. Model.* (2026).
    doi:10.1021/acs.jcim.5c01681
