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
│   ├── data-driven-mdp-bess/      # MDP modeling and analysis
│   └── data-processing/           # Data preparation scripts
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
