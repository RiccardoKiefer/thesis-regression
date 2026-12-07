library(rhdf5)

#Full datasets
data_str <- h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_str.h5"),
                    "/array")
data_surf <- h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_surf.h5"),
                   "/array")

#Datasets without T
red_data_str <- h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "red_data_str.h5"),
                   "/array")
red_data_surf <- h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "red_data_surf.h5"),
                    "/array")

#Datasets without T and feasible meteo parameters 
data_str_fsb <- h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_str_fsb.h5"),
                       "/array")
data_surf_fsb <- h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_surf_fsb.h5"),
                        "/array")

data_str_notl <-h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_str_notl.h5"),
                       "/array")
data_surf_notl <-h5read(file.path(Sys.getenv("THESIS_DATA_DIR", "data"), "data_surf_notl.h5"),
                       "/array")

avg_mod_lin <- 1.3111

Dir <- seq(0, 360, by = 30)
T <- seq(-10, 45, by = 5)
u_star <- seq(0.05, 1.2, by = 0.05)
InvLmo <- c(-0.3, -0.2, -0.1, -0.019, -0.004, 0, 0.004, 0.012, 0.05)



