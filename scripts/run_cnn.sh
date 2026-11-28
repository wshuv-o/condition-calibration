set -e
python -m analysis.cnn seu_gearbox hust paderborn
python -m analysis.cnn_adabn seu_gearbox hust paderborn
