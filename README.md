# Truck-Drone Collaborative Emergency Logistics

This folder contains the model implementation, processed data, and final numerical results for the truck-drone collaborative emergency logistics experiments. To keep the upload package compact, figures and image-generation code are omitted. The values underlying the figures and manuscript tables are retained in the CSV and JSON result files.

## Directory layout

- `model/python/allow_drop_lbbd/`: shared allow-cancel model, risk epigraph, outer-loop LBBD, and LBBD-BB implementation.
- `numerical_experiments/01_norm_ball_wasserstein_comparison/`: synthetic P1-DRO versus finite-support Wasserstein comparison.
- `numerical_experiments/02_shangchuan/`: Shangchuan wind data, instances, and experiments.
  - `01_parameter_sensitivity/`
  - `02_scenario_k_comparison/`
  - `03_main_experiment/` (main K=8 comparison, EVPI/VSS analysis, and cost-component summaries)
  - `04_out_of_sample/` (SP, RO, and P1-DRO holdout evaluation, including paired tests)
  - `05_ccg_lbbd/` (CCG versus LBBD comparison)
- `numerical_experiments/03_pudong/`: Pudong wind data, instances, and experiments.
  - `01_parameter_sensitivity/`
  - `02_scenario_k_comparison/`
  - `03_main_experiment/`
  - `06_operational_sensitivity/` (`pudong_operations` for cost/radius perturbations; `pudong_endurance` for endurance)

## Retained final results

Only the final result sets used in the study are included:

- `numerical_experiments/01_norm_ball_wasserstein_comparison/results/legacy_all_drop_20261210_212717/`
- `numerical_experiments/02_shangchuan/01_parameter_sensitivity/results/run_20261210_220258/`
- `numerical_experiments/02_shangchuan/02_scenario_k_comparison/results/run_20261210_220404/`
- `numerical_experiments/02_shangchuan/03_main_experiment/results/run_20261210_223642/`
- `numerical_experiments/02_shangchuan/03_main_experiment/results/wind_value_k8/`
- `numerical_experiments/02_shangchuan/04_out_of_sample/results/paper_sp_ro_dro_k8/` (including `paired_analysis/`)
- `numerical_experiments/02_shangchuan/05_ccg_lbbd/results/run_20261212_124913/`
- `numerical_experiments/03_pudong/01_parameter_sensitivity/results/final_cases_sensitivity/`
- `numerical_experiments/03_pudong/02_scenario_k_comparison/results/run_20261213_145127/`
- `numerical_experiments/03_pudong/03_main_experiment/results/run_20261213_212351/`
- `numerical_experiments/03_pudong/06_operational_sensitivity/results/pudong_operations/`
- `numerical_experiments/03_pudong/06_operational_sensitivity/results/pudong_endurance/`

`summary.csv`, summary JSON files, and instance-level JSON/CSV files inside these directories contain the reported objectives, bounds, gaps, runtimes, and statuses.

## Environment

The experiments were run with:

- Python 3.10
- Gurobi Optimizer 13.0.0 (a valid Gurobi license is required for solver runs)
- NumPy, pandas, SciPy, scikit-learn, threadpoolctl, and openpyxl (openpyxl is needed only when rebuilding the Shangchuan instances from the source workbooks)

Some runners check that the current Windows user name is `32663`, which is the licensed session used for the recorded experiments. When running under another licensed account, update the corresponding `getpass.getuser()` check in the runner script before execution.

## How to run

Processed data and final results are already included, so the CSV/JSON outputs can be inspected without running Gurobi. To reproduce an experiment, run the corresponding entry script with Python from this directory. Default cases, parameter grids, time limits, and algorithms are defined in each runner and match the retained results.

Shangchuan:

```powershell
python numerical_experiments\02_shangchuan\01_parameter_sensitivity\code\run_experiment.py
python numerical_experiments\02_shangchuan\02_scenario_k_comparison\code\run_experiment.py
python numerical_experiments\02_shangchuan\03_main_experiment\code\run_experiment.py
python numerical_experiments\02_shangchuan\03_main_experiment\code\wind_value.py --resume
python numerical_experiments\02_shangchuan\04_out_of_sample\code\paper_oos.py
python numerical_experiments\02_shangchuan\04_out_of_sample\code\analyze_paired_oos.py
python numerical_experiments\02_shangchuan\05_ccg_lbbd\code\run_experiment.py
```

Pudong:

```powershell
python numerical_experiments\03_pudong\01_parameter_sensitivity\code\run_experiment.py
python numerical_experiments\03_pudong\02_scenario_k_comparison\code\run_experiment.py
python numerical_experiments\03_pudong\03_main_experiment\code\run_experiment.py
python numerical_experiments\03_pudong\06_operational_sensitivity\code\run_experiment.py --factor truck_fixed truck_time drone_time early late unserved service_radius --run-id repro_operations
python numerical_experiments\03_pudong\06_operational_sensitivity\code\run_experiment.py --factor endurance --run-id repro_endurance
```

Wasserstein comparison:

```powershell
python numerical_experiments\01_norm_ball_wasserstein_comparison\code\run_legacy_instances_all_drop.py
```

To rebuild the processed wind vectors, scenarios, diagnostics, and processed instances from source data:

```powershell
python numerical_experiments\02_shangchuan\data\processed\code\build_base_instances.py
python numerical_experiments\02_shangchuan\data\processed\code\build_wind_diagnostics.py
python numerical_experiments\02_shangchuan\data\processed\code\build_instances.py --force

python numerical_experiments\03_pudong\data\processed\code\build_wind_diagnostics.py
python numerical_experiments\03_pudong\data\processed\code\build_base_instances.py
python numerical_experiments\03_pudong\data\processed\code\build_instances.py
```

Reruns create new timestamped result directories, or write to a directory selected with `--run-id`/`--output`. Use a new output name and keep the retained final-result directories unchanged when comparing new runs with the reported results.
