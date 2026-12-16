## Repository structure

```text
data-driven-mdp-bess-for-O-M/
├── Data/
│   ├── Processed/                 # Processed datasets
│   └── Raw/
│       ├── Degradation/           # Raw battery degradation data
│       │   ├── IMPERIAL/          # Imperial battery aging dataset
│       │   └── ISU/               # ISU-ILCC battery aging dataset
│       └── Demand/                # Raw electricity demand data
├── Output/
│   ├── Figures/                   # Generated figures
│   └── Tables/                    # Generated tables
├── src/
│   ├── data_driven_mdp_bess/      # MDP modeling and analysis
│   └── data_processing/          # Data preparation scripts
├── .gitignore
└── README.md
```

## Data availability

Download the raw datasets from the sources below and place them in the corresponding directories.

| Dataset | Download source | Local directory |
| --- | --- | --- |
| Electricity demand (Buildings A, B, and C) | [Energy Demand Management Datasets (Zenodo)](https://zenodo.org/records/19006030) | `Data/Raw/Demand/` |
| Imperial battery aging data | [Imperial dataset (Zenodo)](https://zenodo.org/records/10637534) | `Data/Raw/Degradation/IMPERIAL/` |
| ISU-ILCC battery aging data | [ISU-ILCC Battery Aging Dataset (Figshare)](https://iastate.figshare.com/articles/dataset/_b_ISU-ILCC_Battery_Aging_Dataset_b_/22582234) | `Data/Raw/Degradation/ISU/` |

For electricity demand, download `edificio_A_pro_power_2019.csv`, `edificio_B_pro_power_2019.csv`, and `edificio_C_pro_power_2019.csv`.

For the Imperial dataset, download only the following three files and place them in `Data/Raw/Degradation/IMPERIAL/`:

- `Expt 3 - Cathode Degradation and Li-Plating.zip`
- `Expt 5 - Standard Cycle Aging (Control).zip`
- `experiment_metadata.xlsx`

Please follow the licensing and citation requirements provided by each dataset's authors.

## ISU base transition histograms

After generating `Data/Processed/ISU/base/increments.csv`, run:

```powershell
python src/data_processing/transitions.py
```

This step uses ISU base observations only. Set `N_STATES` and `PERIOD_DAYS` in
`transitions.py` (defaults: 100 damage states from 0 to 0.20 and a seven-day
period). Observed losses are scaled linearly by test duration, including RPT
time. The four nominal experimental actions are 0.25, 0.45, 0.65 and 1.0;
DoD zero is an additional assumed action with no degradation.

Each observation contributes linear interpolation weights to neighboring
starting nodes. Its individual loss is applied at each node, and the destination
is split between neighboring nodes. The weighted histograms are normalized with
equal weight per observation, without averaging cell losses or using the
isotonic dataset. End of life is absorbing; replacement is not included here.

Files are saved in `Output/Precomputed/isu_base/`:

- `transitions.npz`: `P[state, action, next_state]`, weighted counts, damage grid,
  actions, period, and masks for empirical support and valid rows.
- `transitions.csv`: positive transition probabilities and their weighted counts.
- `coverage.csv`: observations, cells, total weight, and status per state-action pair.
- `settings.json`: assumptions and configuration.

Rows without empirical support remain `NaN` and are listed as `missing` in
`coverage.csv`; they are not included in `transitions.csv`. These rows need an
explicit estimation rule before the tensor can be used in a complete MDP.
The tensor period must also match the reward period and discount factor.

The same command generates three PNG figures in
`Output/Figures/ISU/base/Transitions/`: `transition_pmf.png`,
`transition_bubbles.png`, and `transition_heatmap.png`. Each figure shows the
tensor rows nearest damage 0, 0.10, and 0.17, with the actual grid values in the
panel titles. Gray rows indicate missing observations. Figure titles use the
configured transition period (seven days by default).

## Weekly MDP and resale cases

Run the integrated weekly model with:

```powershell
python main.py
```

Select resale cases in `src/data_driven_mdp_bess/parameters.py` using `REVENTAS`.
The current selection is `("codo", "tanh")`; add `"linear"` for the linear
reference. `MESETA` and `CAIDAS` in that same file configure the nonlinear curves.
All curves are evaluated by `src/data_driven_mdp_bess/resale.py`.

Transition paths, the demand bank, and operating rewards are shared across
resale cases. Each curve changes the replacement reward and the resulting
optimal policy. Replacing takes seven days with no service and earns resale
minus battery cost and the expected unmet-demand penalty.

Each case writes its solution and tables to
`Output/Results/weekly_<curve>_n<states>/`. `solution.npz` includes the actual
`resale_values` vector and curve name; `policy_value.csv` includes resale in USD.
`settings.json` records the curve, cost, breakpoints and loss fractions used.
A summary is saved as `Output/Results/resale_comparison_n<states>.csv`.

## IMPERIAL degradation transitions

Run the full weekly MDP and resale-policy cases for IMPERIAL with:

```powershell
python main.py --dataset imperial
```

The IMPERIAL legacy curve fit requires SciPy (`pip install -r requirements.txt`).
The data treatment follows the earlier `main_imperial.py`: Experiments 3 and 5
at 40 C only (six cells), checkups rebased at the one nearest EFC=0, and EFC
calculated as cumulative `Charge Throughput / (2 * q0)`, where `q0` is the
first C/10 capacity. Checkups whose damage does not increase are dropped from
each cell's fit. The remaining points are fitted by nonlinear least squares to
`damage = a * EFC**z`; the power law is extrapolated to the 20% EOL threshold
when measured checkups end sooner. SciPy is used for this power-law fit.

The MDP actions are DoD 0 (assumed idle), measured DoD 0.15, inferred DoDs
0.2–0.9 in steps of 0.1, measured DoD 1.0, and replacement. Intermediate
transition distributions are mixtures of the neighboring measured DoD curve
groups weighted linearly by action distance, matching the legacy
`action_groups` treatment. No synthetic curve noise is added. The fitted data
and action interpolation are used by the current weekly MDP; the legacy
monthly MDP, salvage setup, and economic parameters are not imported. This
keeps the ISU pipeline and the current MDP formulation unchanged while
reproducing the old IMPERIAL data treatment.

The six selected cells are split across different experiments/chemistries for
the two measured DoDs. Thus the DoD effect is confounded with experiment, and
the intermediate actions are interpolations, not new measurements.

IMPERIAL uses the same 100-state damage grid, seven-day period, module energy,
battery cost, demand scenarios, and weekly discount factor as the ISU run. Its
measured DoD anchors and cell-curve fit remain dataset-specific. The constrained
IMPERIAL policy selects only supported actions and is nondecreasing in DoD as
damage rises, followed by a final replacement region.

Processed curves, raw SoH jumps, cell summaries, weekly observations and the
aggregate `data_profile.csv` by experiment/temperature are written to
`Data/Processed/IMPERIAL/`. Transition tensors and coverage are
written to `Output/Precomputed/imperial_base/`; policy results are kept in
`Output/Results/imperial_weekly_<curve>_n<states>/` and do not overwrite ISU
outputs.
Each resale case also writes `global_policy_value.csv` for the unconstrained
Bellman optimum before post-processing. IMPERIAL's `policy_value.csv` and
`optimal_policy_soh.png`
show an upward-monotone staircase: DoD cannot decrease as damage rises, with
replacement at a final cutoff. ISU keeps its existing opposite monotonicity
post-processing unchanged.

To estimate how sensitive the global policy is to which IMPERIAL cells are in
the sample, run a stratified cell bootstrap:

```powershell
python main.py --dataset imperial --bootstrap-replicates 100 --bootstrap-seed 20261215
```

Each replicate resamples whole cell curves with replacement within
experiment-temperature strata, rebuilds transitions and rewards, and solves
the unconstrained Bellman policy. Synthetic curve jitter is disabled in these
replicates so the spread isolates cell-resampling variability. Per-state action
frequencies, replicate values and replacement thresholds are saved under
`Output/Results/imperial_bootstrap/`; the stability heatmap shows the fraction
of replicates selecting each DoD or replacement at each SoH. This quantifies
sample sensitivity; it does not add evidence for unmeasured DoD conditions.

## Figures

All figures use English labels and are saved as PNG at 300 dpi.

- `src/data_processing/plots.py`: demand scenarios, transition PMFs, heatmaps,
  bubbles, and projected observation coverage. The exploratory isotonic plotting
  functions remain here but are not called by the weekly ISU base pipeline.
- `src/data_driven_mdp_bess/plots.py`: optimal policy, optimal value, resale,
  policy evaluation table, simulated weekly energy balance, and expected damage.

`python main.py` generates seven MDP figures per selected resale curve in
`Output/Figures/ISU/base/MDP/weekly_<curve>_n<states>/`. The resale figure uses
the saved reward input vector. The energy balance uses daily service summed
within each week; unmet demand and surplus are not netted across days.
The expected-damage figure uses the operating kernel, leaves unsupported rows
as gaps, and marks the policy's replacement regions separately.

Demand figures remain in `Output/Figures/Demand/`. The transition views and
`data_coverage.png` are saved in `Output/Figures/ISU/base/Transitions/`.
Coverage shows weighted weekly observations, not a count of independent cells.
For `python main.py --dataset imperial`, transition figures are saved in
`Output/Figures/IMPERIAL/Transitions/` and policy figures in
`Output/Figures/IMPERIAL/MDP/`; the shared demand figures are not regenerated.
