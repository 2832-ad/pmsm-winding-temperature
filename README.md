# Estimating PMSM winding temperature with recent operating data

This project estimates the present stator winding temperature from measurements of a permanent magnet synchronous motor. The baseline fits a linear regression to coolant temperature, absolute shaft speed and squared current magnitude. The second model adds an exponentially weighted mean of each input. Both models use the same temperature target and the same data split.

## Results

| Test metric | Latest inputs | With moving averages |
| --- | ---: | ---: |
| Mean absolute error (°C) | 11.44 | 3.85 |
| Root mean square error (°C) | 14.87 | 4.91 |
| Mean of the 11 per-run MAEs (°C) | 11.94 | 3.72 |

The two-minute half-life gave the lowest MAE on ten validation runs. The model with history improved MAE on every test run, but it underestimated the winding temperature by an average of 12.89 °C between minutes 20 and 80 of run 15. These results apply to one motor and one split of complete sessions.

## Run the experiment

Download the repository as a ZIP and extract it, or clone it. Keep all eight numbered data archives together. Run the following commands from the project directory in a Python 3.12 environment.

```shell
python -m pip install -r requirements.txt
python prepare_data.py
python run_experiment.py
python diagnostics.py
python figures.py
```

The scripts work offline after the dependencies are installed. The reference environment used Python 3.12.16. Allow around 1 GB of free disk space. The chart script uses Times New Roman where available.

- `prepare_data.py` reassembles the unmodified CSV and checks its SHA-256 digest.
- `run_experiment.py` writes `metrics.json`, `by_run.csv` and `test_predictions.csv` in the working directory. Rerunning the script replaces these generated outputs. In the JSON, each pair of test scores gives MAE then RMSE in °C.
- `diagnostics.py` checks the predicted values and prints the training summaries, coefficients, validation feature comparisons and test error breakdowns. Metric arrays list MAE, RMSE, signed bias, absolute error percentiles 50/90/95/99/100, fractions within 5 °C and 10 °C, and R².
- `figures.py` recreates Figures 1 through 17 as PNG files. The script depends on the results from `run_experiment.py`.
- `reference_metrics.json` and `reference_by_run.csv` provide the expected results. Minor floating-point differences across platforms are possible.

## Method

NumPy shuffles the sorted profile identifiers with seed 42. Training, validation and testing use 48, 10 and 11 complete runs, respectively. The response is stator_winding. Speed is in thousands of rpm. The load feature is (i_d² + i_q²)/10000. The moving averages start with the first input in each run. They use adjust=False and a half-life in samples equal to twice the desired number of seconds. Each sample spans 0.5 s. No future measurements enter the model.

## Data and attribution

The LEA department at Paderborn University recorded the [Electric Motor Temperature dataset](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature), published by Wilhelm Kirchgässner. The data provider identifies the license as [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). The dataset and data-derived result files here retain that license. This project repackages the rows in eight ZIP files, each with the original header, preserving complete runs and the recorded row order. No sensor values have been changed. The preparation script restores the original measures_v2.csv, which has 1,330,816 rows and 13 columns.

Dataset publication: W. Kirchgässner, O. Wallscheid and J. Böcker, [Estimating Electric Motor Temperatures With Deep Residual Machine Learning](https://doi.org/10.1109/TPEL.2020.3045596), IEEE Transactions on Power Electronics, 36(7), 7480–7488, 2021.

