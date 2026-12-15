# CEOP Branch-and-Bound

This folder contains a standalone copy of the Close-Enough Orienteering Problem (CEOP) branch-and-bound implementation and its direct dependencies.

## Main files

- `source/library/CEOP/bnb.py`: primary CEOP branch-and-bound solver.
- `source/library/CEOP/bnb_bound.py`: conflict-bound variant of the BnB solver.
- `source/library/CEOP/CE_path_TSP.py`: close-enough path TSP subproblem and ordering helpers.
- `source/library/CEOP/geometry.py`: line-segment, disk, and route geometry helpers.
- `source/library/CEOP/helpers.py`: instance loading and plotting helpers.
- `source/library/CEOP/benchmarking.py`: benchmark entry point for the BnB solver.
- `source/library/CEOP/analysis_bnb.py`: BnB result tables and analysis.
- `source/library/CEOP/ablation_study.py`: runs the completion and infeasibility ablations.
- `source/library/CEOP/analysis_ablation.py`: compares BnB and ablation results.
- `source/classes/data_types.py`: shared NumPy type aliases.
- `resources/OP/`: OP benchmark instances.
- `archive/CEOP_BnB/`: existing JSON benchmark results.
- `archive/CEOP_BnB_ablation/`: ablation JSON results and generated analysis.

## Running

From this folder:

```bash
export PYTHONPATH="$PWD/source"
python -m library.CEOP.bnb
```

Gurobi is required for the SOCP subproblems. Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```
