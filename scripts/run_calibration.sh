set -e
python -m analysis.calibration seu_gearbox paderborn nasa_milling denkena cwru femto paderborn_artificial xjtu
python -m analysis.deployment inductive paderborn paderborn_artificial femto denkena nasa_milling xjtu
python -m analysis.deployment fewshot
python -m analysis.deployment --summary
python -m analysis.hust
python -m analysis.calibration_ci
python -m analysis.condition_share
python -m analysis.dataset_level
python -m analysis.robustness seu_gearbox paderborn nasa_milling denkena cwru femto paderborn_artificial hust xjtu
python -m analysis.robustness --summary
python -m analysis.domain_adaptation seu_gearbox paderborn nasa_milling denkena cwru femto paderborn_artificial hust
python -m analysis.domain_adaptation --summary
