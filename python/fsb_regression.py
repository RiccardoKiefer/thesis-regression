import os
from pathlib import Path

import numpy as np
import h5py

#Datsets with only feasible meteorological conditions
with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_str_fsb.h5', 'r') as f:
    data_str_fsb = f['/array'][:]

with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_surf_fsb.h5', 'r') as f:
    data_surf_fsb = f['/array'][:]

data_str_fsb = np.transpose(data_str_fsb, (4, 3, 2, 1, 0))
data_surf_fsb = np.transpose(data_surf_fsb, (4, 3, 2, 1, 0))