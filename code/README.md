# RSMA-V2X mainline code

Simulation code and consolidated results for the RSMA-V2X semantic communication study.

## Requirements

- Python 3.10.22; pinned package versions are in `requirements.txt` and `environment.txt`.
- Local environment: `E:\Graduation_project\project-main\envs\rsma_sem\python.exe`.
- Recreate the environment: `conda create -n rsma_sem python=3.10.22 pip -y; conda activate rsma_sem; python -m pip install -r requirements.txt`.

## Layout

```text
code/
├── configs/v2x_los.yaml       V2X highway-LOS system and channel configuration
├── src/                       model, solvers, and baselines
├── scripts/                   experiment entry points
├── results/                   consolidated JSON results (four files)
├── requirements.txt / environment.txt
└── README.md
```

### `src/` — model and solvers

| File | Responsibility |
|---|---|
| `config.py` | YAML configuration loading and overrides. |
| `channel.py` | V2X path loss, shadowing, fading, and mobility. |
| `model.py` | System parameters, rate model, computation load, and power accounting. |
| `beamforming.py` | Realized-channel MRT/RZF starts and beamformer optimization. |
| `sca_solver.py` | CVXPY/Clarabel SCA problems for RSMA and SDMA. |
| `alternating.py` | Greedy compression-ratio update and alternating outer loop. |
| `semantic_solver.py` | Shared-content reservation, QoS relief, and shared computation. |
| `accuracy.py` | Accuracy-floor helpers kept for API compatibility with the mainline runner. |
| `baselines.py` | SDMA, NOMA-MRT, non-semantic RSMA, and related baseline evaluators. |
| `environment.py` | Seeded semantic environment wrapper. |
| `solver_common.py` | Shared constants and multi-start helper routines. |
| `__init__.py` | Package exports. |

### `scripts/` — entry points

| File | Responsibility |
|---|---|
| `run_kappa.py` | Kappa experiments: `dense` (576 tasks), `fine` (240 tasks), `k025` (96), `k050` (96), or custom `--grid --seeds --arms`. |
| `run_k_sweep.py` | User-count sweep: `base` (288 tasks), `fine` (360), `kappa01` (216). |
| `run_pmax.py` | Nine-point maximum transmit power sweep (96 tasks). |
| `run_baseline.py` | Zero-correlation semantic-RSMA baseline (4 arms × 4 eta levels × 24 seeds). |
| `__init__.py` | Marks the scripts directory as a package. |

### `results/` — consolidated data

| File | Content |
|---|---|
| `baseline.json` | Baseline rows (384) and per-cell summaries (16) for the κ=0 experiments. |
| `kappa.json` | Four merged 24-seed batches, 1008 records total: dense grid, κ=0.25, κ=0.5, fine grid. |
| `k_sweep.json` | Three merged 24-seed batches, 864 records total: base, fine, κ=0.1. |
| `pmax.json` | 96 records, each with nine power points for RSMA and SDMA. |

## Run

All commands run from `code/`.

```powershell
$py = "E:\Graduation_project\project-main\envs\rsma_sem\python.exe"
$env:PYTHONIOENCODING = "utf-8"

# One-seed solver check (writes results/reruns/smoke.json).
& $py scripts\run_kappa.py --grid 0.5:50e6 --seeds 3000 --arms 8_4 --eta 0.6 --out results/reruns/smoke.json

# Full batch entry points (long-running; outputs go to results/reruns by default).
& $py scripts\run_kappa.py --profile dense
& $py scripts\run_kappa.py --profile fine
& $py scripts\run_kappa.py --profile k025
& $py scripts\run_kappa.py --profile k050
& $py scripts\run_k_sweep.py --profile base --workers 6
& $py scripts\run_k_sweep.py --profile fine --workers 6
& $py scripts\run_k_sweep.py --profile kappa01 --workers 6
& $py scripts\run_pmax.py --workers 6
```

Full reruns write batch files under `results/reruns/` and do not overwrite the consolidated JSON files.

## Notes

- The kappa and user-count sweep results are identical to those in `mid-term-final`; the code in this repository focuses on the mainline model without the paper assets, supplementary baselines, and noise-sweep scripts archived in `mid-term-final`.
- This repository is intended for subsequent model and algorithm development. See `../mid-term-final/README.md` for the final paper, figures, and complete archives.
