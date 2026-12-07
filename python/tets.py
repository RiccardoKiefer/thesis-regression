import os
from pathlib import Path

import numpy as np
import h5py

with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_str.h5', 'r') as f:
    data_str = f['/array'][:]

with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_surf.h5', 'r') as f:
    data_surf = f['/array'][:]

data_str = np.transpose(data_str, (4, 3, 2, 1, 0))
data_surf = np.transpose(data_surf, (4, 3, 2, 1, 0))





