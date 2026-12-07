# Thesis Regression Analysis

Python and R analyses from university thesis work. The scripts organize road-level simulation outputs by meteorological conditions and explore linear regression with different predictor sets. The Python and R implementations share the same HDF5 inputs.

## Run

Use the repository root as the working folder.

```bash
python -m pip install -r requirements.txt
python python/subred_regression.py
Rscript r/subred_regression.R
```

The example scripts above require `data/data_str_fin.h5` and `data/data_surf_fin.h5`, with an HDF5 dataset named `/array` in each file. Set `THESIS_DATA_DIR` to use a different input directory. See [DATA.md](DATA.md) for the other input pairs and R dependencies.

`python/interp.ipynb` is an exploratory notebook for the raw SANSA simulation files. Launch Jupyter from the repository root. The raw simulations and derived HDF5 inputs are separate from this code package.
