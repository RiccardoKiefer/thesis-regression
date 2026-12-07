import os
import glob
import pandas as pd
import numpy as np
from typing import List

def get_coordinates(folder):

    # Costruisce il pattern per cercare i .dat nella cartella
    pattern = os.path.join(folder, '*.dat')
    files = glob.glob(pattern)
    files.sort()  # ordina i nomi (facoltativo)

    if not files:
        print(f"Nessun file .dat trovato in: {folder}")
        return None

    # Prende il primo file trovato
    filepath = files[0]

    # Legge il file con pandas, assumendo:
    df = pd.read_csv(filepath, sep='\t', header=0)

    # Verifica che esistano le colonne X e Y
    if 'X' not in df.columns or 'Y' not in df.columns:
        print("Attenzione: il file non contiene le colonne 'X' e 'Y'")
        return None

    # Estrae le coordinate sotto forma di array NumPy
    common_coords = df[['X', 'Y']].values  # shape (N, 2)

    return common_coords

def reduce(folder, coords):

    # Trova tutti i file .dat nella cartella
    files = glob.glob(os.path.join(folder, '*.dat'))
    files.sort()  # eventualmente ordina i file per nome

    # Funzione per leggere un file .dat con separatore tab
    def read_dat_file(filepath):
        # Adatta a seconda del tuo formato (header, skip, etc.)
        df = pd.read_csv(filepath, sep='\t', header=0)
        return df

    # Leggiamo il primo file per identificare le coordinate "X, Y"
    first_file = files[0]
    data_first = read_dat_file(first_file)

    # Estrarre coords_all (colonne X, Y).
    # Adatta i nomi se sono diversi nel tuo file.
    coords_all = data_first[['X', 'Y']].values  # shape (M, 2)

    # Creiamo idx per memorizzare la riga corrispondente a ciascuna coords
    idx = np.zeros((coords.shape[0],), dtype=int)

    # Per ogni coordinata di "coords", cerchiamo la riga corrispondente in coords_all
    for i in range(coords.shape[0]):  # i -> 0..(N-1)
        found_index = -1
        for j in range(coords_all.shape[0]):
            # Confronto riga coords(i,:) con coords_all(j,:)
            if np.all(coords[i, :] == coords_all[j, :]):
                found_index = j
                break
        if found_index == -1:
            # Se non trovato, idx(i) rimane 0 (oppure potresti mettere -1)
            print(f"Attenzione: coords {coords[i, :]} non trovata nel primo file")
        idx[i] = found_index

    return idx

def total(folder: str) -> List[pd.DataFrame]:
    files = [f for f in os.listdir(folder) if f.endswith('.dat')]
    files.sort()
    hourly_concentration = []

    for file in files:
        filepath = os.path.join(folder, file)
        data = pd.read_csv(filepath, delimiter='\t')
        hourly_concentration.append(data.iloc[:, 1:])  # Esclude la prima colonna

    return hourly_concentration

def find_bracket(vec, val):
    vec = np.array(vec)
    vec = np.sort(vec)  # Ensure sorted

    idx_low = np.where(vec <= val)[0]
    idx_high = np.where(vec >= val)[0]

    val_low = vec[idx_low[-1]] if idx_low.size > 0 else vec[0]
    val_high = vec[idx_high[0]] if idx_high.size > 0 else vec[-1]

    return val_low, val_high

def interp_3d(basedir, m, theta, T, u_star, InvLmo):
    import pandas as pd
    import os

    # Trova gli estremi inferiori e superiori per ciascuna variabile
    Tlow, Thigh = find_bracket(T, m['T'])
    Ustarlow, Ustarhigh = find_bracket(u_star, m['Ustar'])
    InvLmolow, InvLmohigh = find_bracket(InvLmo, m['InvLmo'])

    # Distanze relative per interpolazione
    xd = (m['T'] - Tlow) / (Thigh - Tlow) if Thigh != Tlow else 0
    yd = (m['Ustar'] - Ustarlow) / (Ustarhigh - Ustarlow) if Ustarhigh != Ustarlow else 0
    zd = (m['InvLmo'] - InvLmolow) / (InvLmohigh - InvLmolow) if InvLmohigh != InvLmolow else 0

    def clean_float(x):
        """Converte un float in stringa senza zeri finali inutili."""
        return ('%.10f' % x).rstrip('0').rstrip('.')

    def build_path(u, t, invlmo):
        return os.path.join(
            basedir,
            f"RESULTS_Ustar{clean_float(u)}_Dir{int(theta)}_Temp{int(t)}_InvLmo{clean_float(invlmo)}/RUES_PAR_HEURE"
        )

    def read_c_nox(path):
        file = [f for f in os.listdir(path) if f.endswith('.dat')][0]
        df = pd.read_csv(os.path.join(path, file), delimiter='\t')
        return df['C_NOX'].to_numpy()

    # Lettura dei dati interpolati
    c_000 = read_c_nox(build_path(Ustarlow, Tlow, InvLmolow))
    c_001 = read_c_nox(build_path(Ustarlow, Tlow, InvLmohigh))
    c_010 = read_c_nox(build_path(Ustarlow, Thigh, InvLmolow))
    c_011 = read_c_nox(build_path(Ustarlow, Thigh, InvLmohigh))
    c_100 = read_c_nox(build_path(Ustarhigh, Tlow, InvLmolow))
    c_101 = read_c_nox(build_path(Ustarhigh, Tlow, InvLmohigh))
    c_110 = read_c_nox(build_path(Ustarhigh, Thigh, InvLmolow))
    c_111 = read_c_nox(build_path(Ustarhigh, Thigh, InvLmohigh))

    # Interpolazione trilineare
    c_00 = c_000 * (1 - xd) + c_100 * xd
    c_01 = c_001 * (1 - xd) + c_101 * xd
    c_10 = c_010 * (1 - xd) + c_110 * xd
    c_11 = c_011 * (1 - xd) + c_111 * xd

    c_0 = c_00 * (1 - yd) + c_10 * yd
    c_1 = c_01 * (1 - yd) + c_11 * yd

    c = c_0 * (1 - zd) + c_1 * zd

    return c

def interp_3d_new(data, m, theta, Dir, T, u_star, InvLmo):

    # Trova gli estremi inferiori e superiori per ciascuna variabile
    Tlow, Thigh = find_bracket(T, m['T'])
    Ustarlow, Ustarhigh = find_bracket(u_star, m['Ustar'])
    InvLmolow, InvLmohigh = find_bracket(InvLmo, m['InvLmo'])

    Dir = list(Dir)
    T = list(T)
    u_star = list(u_star)

    iD = Dir.index(theta)

    iT_low = T.index(Tlow)
    iT_high = T.index(Thigh)
    iU_low = u_star.index(Ustarlow)
    iU_high = u_star.index(Ustarhigh)
    iL_low = InvLmo.index(InvLmolow)
    iL_high = InvLmo.index(InvLmohigh)

    # Distanze relative per interpolazione
    xd = (m['T'] - Tlow) / (Thigh - Tlow) if Thigh != Tlow else 0
    yd = (m['Ustar'] - Ustarlow) / (Ustarhigh - Ustarlow) if Ustarhigh != Ustarlow else 0
    zd = (m['InvLmo'] - InvLmolow) / (InvLmohigh - InvLmolow) if InvLmohigh != InvLmolow else 0

    # Lettura dei dati interpolati
    c_000 = data[:, iD, iT_low, iU_low, iL_low]
    c_001 = data[:, iD, iT_low, iU_low, iL_high]
    c_010 = data[:, iD, iT_low, iU_high, iL_low]
    c_011 = data[:, iD, iT_low, iU_high, iL_high]
    c_100 = data[:, iD, iT_high, iU_low, iL_low]
    c_101 = data[:, iD, iT_high, iU_low, iL_high]
    c_110 = data[:, iD, iT_high, iU_high, iL_low]
    c_111 = data[:, iD, iT_high, iU_high, iL_high]

    # Interpolazione trilineare
    c_00 = c_000 * (1 - xd) + c_100 * xd
    c_01 = c_001 * (1 - xd) + c_101 * xd
    c_10 = c_010 * (1 - xd) + c_110 * xd
    c_11 = c_011 * (1 - xd) + c_111 * xd

    c_0 = c_00 * (1 - yd) + c_10 * yd
    c_1 = c_01 * (1 - yd) + c_11 * yd

    c = c_0 * (1 - zd) + c_1 * zd

    return c








