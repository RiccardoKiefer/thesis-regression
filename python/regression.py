import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

#Full Datasets
with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_str.h5', 'r') as f:
    data_str = f['/array'][:]

with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_surf.h5', 'r') as f:
    data_surf = f['/array'][:]

data_str = np.transpose(data_str, (4, 3, 2, 1, 0))
data_surf = np.transpose(data_surf, (4, 3, 2, 1, 0))

# --- Vettori dei parametri (esempi; sostituisci con i tuoi) ---
Dir = np.arange(0, 365 + 1, 5)
T = np.arange(-10, 50, 5)
u_star = np.arange(0.05, 1.25, 0.05)
InvLmo = np.array([-0.3, -0.2, -0.1, -0.019, -0.004, 0, 0.004, 0.012, 0.05])

# --- Carica gli array 5D [road, Dir, T, u*, InvLmo] ---
# Supponiamo che siano già caricati come numpy array
# data_str.shape = (nRoad, len(Dir), len(T), len(u_star), len(InvLmo))
# data_surf.shape = (nRoad, len(Dir), len(T), len(u_star), len(InvLmo))

nRoad = data_str.shape[0]
avg_mod_lin = 1.3111  # assegna il valore corretto

# --- Crea la griglia dei parametri meteorologici ---

# --- Preallocazione liste ---
X_all, Y_all, R_all = [], [], []

for r in range(nRoad):
    C_r = (1 / avg_mod_lin) * data_str[r] + data_surf[r]
    shape_r = C_r.shape  # shape: (len(Dir), len(T), len(u), len(InvL))

    DD, TT, UU, LL = np.meshgrid(
        Dir[:shape_r[0]],
        T[:shape_r[1]],
        u_star[:shape_r[2]],
        InvLmo[:shape_r[3]],
        indexing='ij'
    )

    param_matrix = np.column_stack([
        DD.ravel(), TT.ravel(), UU.ravel(), LL.ravel()
    ])

    C_r_flat = C_r.ravel()

    if len(C_r_flat) != len(param_matrix):
        print(f"[ERRORE] Lunghezza mismatch a strada {r}: {len(C_r_flat)} vs {len(param_matrix)}")
        continue

    Y_all.append(C_r_flat)
    X_all.append(param_matrix)
    R_all.append(np.full(len(C_r_flat), r + 1))

# --- Costruzione del dataframe ---
X_total = np.vstack(X_all)
Y_total = np.concatenate(Y_all)
R_total = np.concatenate(R_all)

df = pd.DataFrame({
    'Dir': X_total[:, 0],
    'Temp': X_total[:, 1],
    'Ustar': X_total[:, 2],
    'InvLmo': X_total[:, 3],
    'Road': R_total,
    'NOx': Y_total
})

# --- Aggiungi sin e cos della direzione ---
df['Sindir'] = np.sin(np.deg2rad(df['Dir']))
df['Cosdir'] = np.cos(np.deg2rad(df['Dir']))

# --- Campiona 1% dei dati ---
# df_reduced = df.sample(frac=0.2, random_state=42)

# --- Split train/test ---
X = df[['Sindir', 'Cosdir', 'Temp', 'Ustar', 'InvLmo', 'Road']]
X = pd.get_dummies(X.astype({'Road': 'category'}), drop_first=True)  # dummy per Road
y = df['NOx']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Modello di regressione ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Predizione e RMSE ---
ypred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, ypred))
print(f'RMSE su test set = {rmse:.3f} µg/m³')

# --- Coefficienti ---
coeff_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_})
print('--- Coefficienti del modello ---')
print(coeff_df)








