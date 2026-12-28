# Ranking-Aware Machine Unlearning for Molecular Geometry Selection

**Can Polat**<sup>1</sup>, **Mustafa Kurban**<sup>2,3</sup>, **Erchin Serpedin**<sup>1</sup>, **Hasan Kurban**<sup>4</sup>

1. Department of Electrical and Computer Engineering, Texas A&M University, College Station, Texas, USA
2. Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar
3. Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey
4. College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar

## Abstract

Recalculating molecular energies can change the preferred geometry even when the overall ranking is nearly preserved. In a dataset of neutral dipeptides, the lowest-energy conformer changed for 44 of 87 affected molecules despite a mean Kendall's τ_b of 0.932. How can a model revise its recommendations when a curator withdraws a suspect energy before a replacement is available? We introduce PhaseMend, a machine unlearning method for molecular geometry selection. It shrinks weights toward their initial values according to prediction sensitivity and the number of withdrawn labels, then recovers on retained energy differences. A distance-based correction gives each geometry a single energy independent of the other candidates. Across four architectures and three datasets, PhaseMend lowers mean gap error and gap disagreement between label histories in all 96 comparisons with eight standalone updates. It lowers the energy penalty of the selected geometry in 93. On the withdrawn records themselves, PhaseMend reduces mean disagreement in 46 of 48 comparisons across two architectures. We withdrew the original labels of 836 recalculated conformers and ranked 704 other conformers of the same dipeptides. Exact selection of the reference minimum rose from about 21% to 60.2% with CGCNN and 65.9% with PaiNN.

**Keywords** — Machine unlearning, molecular geometry selection, conformer ranking, graph neural networks, computational chemistry.

## Installation

Python 3.10 or newer is required. Install the package and all experiment dependencies from the repository root.

```bash
python -m pip install '.[backbones,experiments,test]'
```

The original CGCNN and PaiNN checkpoints use PyTorch 2.8.0 with CUDA 12.8. PhaseMend evaluation and runtime measurements use PyTorch 2.11.0 with CUDA 12.8 on an NVIDIA RTX 5090. Select the matching [PyTorch distribution](https://pytorch.org/get-started/locally/) for GPU execution.

The `materials_unlearning.phasemend` module provides `update_network`, `fit_random_effects_residual_ridge` and `predict_residual_ridge`.

## Verify the paper results

```bash
python experiments/verify_results.py
python -m pytest tests
```

The first command checks the release evidence hashes, paper-table values, per-seed aggregates, headline comparison counts and runtime repetitions. It uses Python's standard library and the records shipped with this repository.

| Evidence | Record |
|---|---|
| Development and held-out partitions | [splits](splits/) |
| Four-backbone ranking, ablations, withdrawn disagreement, controls and SPICE | [phasemend_results.json](results/phasemend_results.json) |
| Single and sequential requests and reordered labels | [phasemend_stress_results.json](results/phasemend_stress_results.json) |
| GEOM-BACE withdrawal-rule eligibility | [geom_bace_eligibility.json](results/geom_bace_eligibility.json) |
| SPICE geometry matching and energy corrections | [spice_correction_analysis.json](results/spice_correction_analysis.json) |
| GPU runtime and equivalence checks | [table_s7_gpu_benchmark](results/table_s7_gpu_benchmark/) |
| SHA-256 and source-revision inventory | [manifest.json](results/manifest.json) |

## Data sources

| Dataset | Source | Held-out group |
|---|---|---|
| QM7-X | [QM7-X archive](https://zenodo.org/records/4288677), [duplicate list](https://zenodo.org/records/4288677/files/DupMols.dat) | Parent molecule |
| ANI-1ccx | [ANI-1x and ANI-1ccx HDF5](https://ndownloader.figshare.com/files/18112775) | Formula |
| GEOM-BACE | [BACE water conformers](https://dataverse.harvard.edu/api/access/datafile/5861151), [BACE CSV](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv) | Connectivity |
| SPICE | [1.1.2](https://doi.org/10.5281/zenodo.7338495), [2.0.1](https://doi.org/10.5281/zenodo.10975225), [QCArchive](https://ml.qcarchive.molssi.org) datasets 350 and 402 | Dipeptide conformers with unchanged energies |

Prepare the source packs for ANI-1ccx, GEOM-BACE and SPICE.

```bash
python experiments/runners/prepare_paired_molecular_benchmarks.py --dataset ani1ccx --raw-dir data/ani1ccx --out runs/ani1ccx_paired_s123.npz
python experiments/runners/prepare_paired_molecular_benchmarks.py --dataset geom_bace --raw-dir data/geom_bace --out runs/geom_bace_paired_s123.npz
python experiments/runners/audit_spice_dipeptide_curation.py --cache-dir runs/spice_cache --out runs/spice_audit
python experiments/runners/prepare_spice_dipeptides.py --spice-cache runs/spice_cache --out runs/spice_dipeptides_split
python experiments/runners/analyze_spice_corrections.py --cache-dir runs/spice_cache --split-dir runs/spice_dipeptides_split --out runs/spice_correction_analysis.json
```

Reproduce the GEOM-BACE withdrawal-rule bounds using the original BACE entries.

```bash
mkdir -p data
curl -fsSL https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv -o data/bace.csv
python experiments/runners/audit_geom_bace_eligibility.py --bace-csv data/bace.csv --out runs/geom_bace_eligibility.json
```

Add `--paired-pack runs/geom_bace_paired_s123.npz` to also verify the frozen source-pack counts.

## Frozen inputs and experiment replay

Restore the original prepared data, checkpoint banks and prediction archives under `runs/`. The split manifests and experiment ledgers record their roles, identities and SHA-256 digests for exact replay.

| Path relative to `runs/` | Contents |
|---|---|
| `qm7x_multifidelity_s123.npz`, `repair_inputs/DupMols.dat` | Original QM7-X source pack and duplicate list |
| `ani1ccx_paired_s123.npz`, `geom_bace_paired_s123.npz`, `phasemend_opt_dev/splits/` | Original paired-energy packs and frozen development partitions |
| `repair_splits/`, `transfer_inputs/molecules/` | Prepared development arrays and manifests |
| `outer_inputs/`, `outer_graphs/` | Held-out evaluation arrays and label-free graphs |
| `final/`, `transfer/`, `gpu_repair/`, `repair_coverage/`, `painn_final/` | CGCNN and PaiNN training and checkpoint banks |
| `dimenetpp_final/`, `mace_final/` | DimeNet++ and MACE training and checkpoint banks |
| `outer_predictions/`, `painn_outer_predictions/`, `dimenetpp_outer_predictions/`, `mace_outer_predictions/` | Held-out prediction archives |
| `matched_retained/`, `painn_retained/`, `unranked_stage_predictions/` | Retained and original-stage predictions |
| `review/centered/`, `review/aligned/`, `review/loss_free/`, `review/extra/`, `review/requests/` | Retraining controls, aligned recovery and withdrawal stress banks |
| `qm7x_stress_splits/`, `qm7x_stress_rev_perm_s0/` | QM7-X reordered withdrawal splits and checkpoint banks |
| `spice_dipeptides_split/`, `spice_dipeptides_seed0/`, `review/spice/` | SPICE split, checkpoint and control predictions |
| `phasemend_3seed/bank/` | Saved PhaseMend predictions used for timing equivalence |

With the original source packs and frozen development partition files in place, prepare the molecular query arrays using fresh output directories.

```bash
python experiments/runners/prepare_repair_splits.py --panels qm7x --out runs/repair_splits
python experiments/runners/prepare_transfer_molecules.py --source runs --panels ani1ccx geom_bace --out runs/transfer_inputs/molecules
python experiments/runners/prepare_outer.py --source runs --panels qm7x ani1ccx geom_bace --out runs/outer_inputs
python experiments/prepare_query_graphs.py --source runs/outer_inputs --out runs/outer_graphs
```

```bash
python experiments/verify_inputs.py
```

Use `--scope main` to check the main evaluation inputs only. The experiment runners validate checkpoint, prediction and cache identities when loading their archives.

Split construction uses the eligibility, duplicate and connectivity rules recorded in the split manifests. Method components and hyperparameters were selected on development splits and development seeds. The records contain the original outer-split protocol identifiers and training and evaluation source hashes.

| Operation | Runner in `experiments/runners/` |
|---|---|
| Initial training and standalone updates | `run_final.py` |
| Frozen checkpoint inference | `predict_outer.py`, `replay_retained.py`, `replay_unranked_stages.py` |
| DimeNet++ and MACE controls and scoring | `extra_backbone_runs.py`, `extra_backbone_report.py`, `compare_ranking_fits.py` |
| Molecular diagnostics | `diagnose_conformers.py`, `compare_centered.py` |
| Centered and pairwise retraining | `centered_training.py`, `aligned_recovery.py` |
| Loss-free and successive withdrawal controls | `loss_free_dampening.py`, `withdrawal_requests.py` |
| SPICE training and controls | `run_spice_dipeptides.py`, `spice_controls.py` |
| QM7-X reordered withdrawal training | `run_qm7x_stress_tests.py` |

### Main experiments

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/runners/evaluate_phasemend.py --cg-root runs --painn-root runs --dimenetpp-root runs --mace-root runs --dimenetpp-ledger results/dimenetpp_outer_results.json --mace-ledger results/mace_outer_results.json --bank runs/replay/phasemend/bank --out runs/replay/phasemend/results.json
```

The runner evaluates PhaseMend, the recovered network without correction, the unchanged network, retraining controls and eight standalone updates. It scores the affected and unaffected held-out families separately, averages three training seeds and uses paired parent bootstrap intervals with 10,000 draws.

### Withdrawal tests

```bash
python experiments/runners/prepare_qm7x_stress_splits.py --base-split runs/repair_splits/qm7x.npz --multifidelity-source runs/qm7x_multifidelity_s123.npz --out runs/qm7x_stress_splits
python experiments/runners/evaluate_phasemend_stress.py --painn-root runs --request-panels ani1ccx geom_bace qm7x --designs singles sequential --cache-dir runs/replay/stress_bank --out runs/replay/stress_results.json
```

### GPU timing

```bash
python experiments/runners/benchmark_table_s7_gpu.py --cgcnn-runs-root runs --painn-runs-root runs --phasemend-bank runs/phasemend_3seed/bank --repetitions 3 --out-dir runs/replay/table_s7
```

The benchmark measures update-only and end-to-end wall time for history A with three technical repetitions per seed. It reports the mean and sample standard deviation of the per-seed medians.

## Citation

```bibtex
@misc{polat_phasemend,
  title = {Ranking-Aware Machine Unlearning for Molecular Geometry Selection},
  author = {Polat, Can and Kurban, Mustafa and Serpedin, Erchin and Kurban, Hasan},
  howpublished = {Preprint},
  url = {https://github.com/KurbanIntelligenceLab/PhaseMend}
}
```

## License

[MIT](LICENSE)
