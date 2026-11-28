# Condition calibration

## Operating-condition calibration of time-series features for fault diagnosis on unseen units and conditions

## Method

![Fault diagnosis with condition calibration](assets/architecture.png)

A window recorded under operating condition *c* passes through a feature package φ (tsfresh, TSFEL, catch22,
seglearn, MiniRocket or any other) that is not trained on labels. Each feature is standardised with the mean and
standard deviation of its condition, estimated from unlabelled windows of that condition, and the calibrated
features enter an unchanged classifier. Labels are used only to fit the classifier on the training units.

## Requirements

Python 3.10+ and `pip install -r requirements.txt`. The convolutional network additionally needs PyTorch.

The calibration alone is a small package:

```bash
pip install .
```

```python
from condition_calibration import ConditionCalibrator

cal = ConditionCalibrator().fit(X_train, condition_train)
model.fit(cal.transform(X_train, condition_train), y_train)
y_new = model.predict(cal.transform(X_new, condition_new))
```

A condition absent from training is calibrated from its own unlabelled windows.

## Datasets

| Dataset | Source | Held-out unit |
|---|---|---|
| NASA milling | [NASA PCoE](https://phm-datasets.s3.amazonaws.com/NASA/) | cutting case |
| Denkena milling | [Mendeley Data](https://doi.org/10.17632/zpxs87bjt8) | tool |
| FEMTO / PRONOSTIA | [NASA PCoE](https://phm-datasets.s3.amazonaws.com/NASA/) | bearing |
| Paderborn | [Zenodo](https://zenodo.org/records/15845309) | bearing |
| CWRU | [Case Western Reserve University](https://doi.org/10.1016/j.ymssp.2015.04.021) | fault size |
| SEU gearbox | [GitHub](https://github.com/cathysiyu/Mechanical-datasets) | speed–load condition |
| Turning | [Mendeley Data](https://doi.org/10.17632/hvm4wh3jzx.1) | cutting setting |
| Bosch CNC | [Tnani et al. 2022](https://doi.org/10.1016/j.procir.2022.04.022) | machine |
| HUST bearings | [Zhao et al. 2024](https://doi.org/10.1016/j.ress.2024.109964) | speed |
| XJTU-SY | [Wang et al. 2020](https://doi.org/10.1109/TR.2018.2882682) | bearing |

Place the data under `datasets/` (or set `CC_DATA`). `python -m data.download datasets` fetches NASA milling,
FEMTO, CWRU, SEU and Paderborn.

## Usage

```bash
# feature packages on the main datasets, random split and held-out units
bash scripts/run_benchmark.sh

# condition calibration, deployment settings, domain adaptation, robustness
bash scripts/run_calibration.sh

# convolutional network with and without calibration, and AdaBN
bash scripts/run_cnn.sh

# tables and figures from the stored results (no data needed)
python make_tables.py
python make_figures.py

# everything
bash scripts/run_all.sh
```

Every analysis writes JSON files under `results/`; `make_tables.py` and `make_figures.py` rebuild every table
and figure of the paper from them.

| Folder | Contents |
|---|---|
| `condition_calibration/` | the calibration package |
| `data/` | dataset loaders and download |
| `pipeline/` | feature extraction, models, validation designs, calibration |
| `analysis/` | the analyses of the paper |
| `results/` | result files of every analysis |
| `tables/`, `figures/` | tables and figures of the paper |

## Results

Condition calibration raised held-out-unit balanced accuracy in 67 of 94 combinations of dataset, feature set and
classifier, and its median gain was positive in 8 of 9 datasets. On an unseen gearbox condition the best feature set rose from 0.58 to 0.73:

![Best feature set per dataset without and with calibration](assets/fig_calibration.png)

Without calibration every window of the unseen SEU condition is assigned to two of the five gear states; with
calibration Chipped and Health are recognised almost without error:

![Confusion matrices without and with calibration](assets/fig_confusion.png)

## License

MIT
