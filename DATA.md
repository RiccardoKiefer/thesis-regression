# Input data and R dependencies

Store the original HDF5 files in `data/`, or set `THESIS_DATA_DIR`. The original array shape and axis order are expected by each script.

| Analysis | Street and surface inputs |
| --- | --- |
| Full regression | `data_str.h5`, `data_surf.h5` |
| Reduced regression | `red_data_str.h5`, `red_data_surf.h5` |
| Meteorological subset | `data_str_fin.h5`, `data_surf_fin.h5` |
| Alternate subset | `data_str_notl.h5`, `data_surf_notl.h5` |
| Fixed-background variants | `data_str_fsb.h5`, `data_surf_fsb.h5`, `red_data_str_fsb.h5`, `red_data_surf_fsb.h5` |

For the exploratory notebook, place the raw simulation tree at `data/SANSA1y/` with the `INPUT/` and `RESULTS/` paths specified in its first cell. The notebook also expects the precomputed interpolation archive `data/interp_data_double dir.npz` (or the same filename under `THESIS_DATA_DIR`). Use the original trusted archive.

For R, install `abind`, `caret`, `dplyr` and `ggplot2` from CRAN, and `rhdf5` through Bioconductor.

```r
install.packages(c("abind", "caret", "dplyr", "ggplot2", "BiocManager"))
BiocManager::install("rhdf5")
```
