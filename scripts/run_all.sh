set -e
bash scripts/run_benchmark.sh
bash scripts/run_calibration.sh
bash scripts/run_cnn.sh
python make_tables.py
python make_figures.py
python make_architecture.py
