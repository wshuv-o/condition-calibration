set -e
python -m data.download datasets
python -m data.nasa_milling datasets/nasa/mill.mat results/nasa_milling
python -m data.denkena datasets/denkena/subsample results/denkena
python -m data.femto datasets/femto/FEMTOBearingDataSet.zip datasets/femto/extracted results/femto
python -m data.paderborn datasets/paderborn/extracted results/paderborn
python -m data.cwru datasets/cwru results/cwru
python -m data.seu_gearbox datasets/seu results/seu_gearbox
python -m analysis.seglearn
python -m analysis.further_datasets turning bosch paderborn_artificial
python -m analysis.decomposition
python -m analysis.decomposition_further
python -m analysis.metadata nasa_milling denkena femto paderborn cwru seu_gearbox
python -m analysis.amplitude nasa_milling denkena femto paderborn cwru seu_gearbox
python -m analysis.amplitude --summary
python -m analysis.amplitude_normalised datasets/seu results/seu_gearbox
