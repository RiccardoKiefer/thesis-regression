# Carica pacchetti
library(abind)     # per combinare array
library(dplyr)     # per manipolazione dati
library(caret)     # per train/test split
library(ggplot2)
library(rhdf5)

# Supponiamo che questi oggetti siano già caricati:
# data_str_notl, data_surf_notl: array 5D [586 x 73 x 12 x 24 x 9]
# Dir, T, u_star, InvLmo: vettori dei parametri
# avg_mod_lin: scalare

data_str_notl <-h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_str_notl.h5"),
                       "/array")
data_surf_notl <-h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_surf_notl.h5"),
                        "/array")
avg_mod_lin <- 1.3111

Dir <- seq(0, 360, by = 30)
u_star <- seq(0.05, 1.2, by = 0.05)
InvLmo <- c(-0.3, -0.004, 0,0.012)

nRoad <- dim(data_str_notl)[1]

# --- Genera tutte le combinazioni di parametri meteo ---
combs <- expand.grid(Dir = Dir, Ustar = u_star, InvLmo = InvLmo)
nComb <- nrow(combs)

# --- Preallocazione liste ---
X_list <- vector("list", nRoad)
Y_list <- vector("list", nRoad)
R_list <- vector("list", nRoad)

for (r in 1:nRoad) {
  C_r <- (1 / avg_mod_lin) * data_str_notl[r,,,] + data_surf_notl[r,,,]
  Y_list[[r]] <- as.vector(C_r)
  X_list[[r]] <- combs
  R_list[[r]] <- rep(r, nComb)
}

# --- Unisci in un unico dataframe ---
X <- do.call(rbind, X_list)
Y <- unlist(Y_list)
R <- unlist(R_list)

# --- Aggiungi sin e cos della direzione ---
X$Sindir <- sinpi(X$Dir / 180)
X$Cosdir <- cospi(X$Dir / 180)

# --- Costruisci dataframe finale ---
tbl <- data.frame(
  Sindir = X$Sindir,
  Cosdir = X$Cosdir,
  Ustar = X$Ustar,
  InvLmo = X$InvLmo,
  Road = as.factor(R),
  NOx = Y
)

# --- Campiona un subset dell'1% (es. 2% come in MATLAB) ---
set.seed(123)  # per riproducibilità
subset_idx <- runif(nrow(tbl)) < 0.01
tbl_reduced <- tbl[subset_idx, ]

# --- Train/test split ---
set.seed(123)
train_idx <- createDataPartition(tbl_reduced$NOx, p = 0.8, list = FALSE)
trainTbl <- tbl_reduced[train_idx, ]
testTbl  <- tbl_reduced[-train_idx, ]

# --- Regressione lineare ---
lm_model <- lm(NOx ~ Sindir + Cosdir + Ustar + InvLmo + Road, data = trainTbl)
summary(lm_model)

# --- Predizione su test set ---
ypred <- predict(lm_model, newdata = testTbl)
rmse_test <- sqrt(mean((ypred - testTbl$NOx)^2))
cat(sprintf("RMSE su test set = %.3f µg/m³\n", rmse_test))

# --- Coefficienti ---
print(summary(lm_model)$coefficients)
