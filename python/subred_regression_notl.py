import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

#Datasets without T, subset of meterological parameter and no outliers
with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_str_notl.h5', 'r') as f:
    data_str_notl = f['/array'][:]

with h5py.File(Path(os.environ.get('THESIS_DATA_DIR', 'data')) / 'data_surf_notl.h5', 'r') as f:
    data_surf_notl = f['/array'][:]

data_str_notl = np.transpose(data_str_notl, (3, 2, 1, 0))
data_surf_notl = np.transpose(data_surf_notl, (3, 2, 1, 0))

# --- Parametri ---
Dir_fin = np.arange(0, 365 + 1, 30)
u_fin = np.arange(0.05, 1.25, 0.05)
InvLmo_fin = np.array([-0.3, -0.004, 0, 0.012])
avg_mod_lin = 1.3111

# Supponiamo che:
# data_str_notl.shape == (nRoad, len(Dir_fin), len(u_fin), len(InvLmo_fin))
# data_surf_notl.shape == identico

nRoad = data_str_notl.shape[0]

# --- Genera combinazioni meteo ---
DD, UU, LL = np.meshgrid(Dir_fin, u_fin, InvLmo_fin, indexing='ij')
param_matrix = np.column_stack([DD.ravel(), UU.ravel(), LL.ravel()])
nParam = param_matrix.shape[0]

# --- Preallocazione liste ---
X_list = []
Y_list = []
R_list = []

for r in range(nRoad):
    C_r = (1 / avg_mod_lin) * data_str_notl[r] + data_surf_notl[r]
    C_r_flat = C_r.ravel()

    if len(C_r_flat) != nParam:
        print(f"[ERRORE] Lunghezza mismatch alla strada {r}: {len(C_r_flat)} vs {nParam}")
        continue

    X_list.append(param_matrix)
    Y_list.append(C_r_flat)
    R_list.append(np.full_like(C_r_flat, r + 1))  # ID strada

# --- Costruzione dataframe finale ---
X_total = np.vstack(X_list)
Y_total = np.concatenate(Y_list)
R_total = np.concatenate(R_list)

df = pd.DataFrame({
    'Dir': X_total[:, 0],
    'Ustar_raw': X_total[:, 1],
    'InvL': X_total[:, 2],
    'Road': R_total,
    'NOx': Y_total
})

# --- Trasformazioni ---
df['Dirsin'] = np.sin(np.deg2rad(df['Dir']))
df['Dircos'] = np.cos(np.deg2rad(df['Dir']))
df['Ustar'] = df['Ustar_raw']

# --- Seleziona le colonne finali ---
df_model = df[['Dirsin', 'Dircos', 'Ustar', 'InvL', 'Road', 'NOx']].dropna(axis=1)

# --- Dummy coding per Road ---
X = df_model.drop(columns='NOx')
X = pd.get_dummies(X.astype({'Road': 'category'}), drop_first=True)
y = df_model['NOx']

# --- Train/test split (80/20) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Modello lineare ---
lm = LinearRegression()
lm.fit(X_train, y_train)

# --- Valutazione ---
ypred = lm.predict(X_test)
rmse_test = np.sqrt(mean_squared_error(y_test, ypred))
print(f'RMSE su test set = {rmse_test:.3f} µg/m³')

# --- Coefficienti ---
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': lm.coef_
})
print('--- Coefficienti del modello ---')
print(coef_df)

