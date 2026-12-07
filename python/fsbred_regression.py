import os
from pathlib import Path

import numpy as np
import h5py

#Datsets without T and only feasible meteorological conditions
with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'red_data_str_fsb.h5', 'r') as f:
    red_data_str_fsb = f['/array'][:]

with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'red_data_surf_fsb.h5', 'r') as f:
    red_data_surf_fsb = f['/array'][:]

red_data_str_fsb = np.transpose(red_data_str_fsb, (3, 2, 1, 0))
red_data_surf_fsb = np.transpose(red_data_surf_fsb, (3, 2, 1, 0))