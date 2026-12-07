import numpy as np

def fractional_bias(Cm, Cp):
    Cm, Cp = np.array(Cm), np.array(Cp)
    return 2 * np.mean(Cp - Cm) / (np.mean(Cp) + np.mean(Cm))

def relative_error(Cm, Cp):
    Cm, Cp = np.array(Cm), np.array(Cp)
    return 2 * np.mean(np.abs(Cp - Cm)) / (np.mean(Cp) + np.mean(Cm))

def nmse(Cm, Cp):
    Cm, Cp = np.array(Cm), np.array(Cp)
    return np.mean((Cp - Cm) ** 2) / (np.mean(Cm) * np.mean(Cp))

def correlation_coefficient(Cm, Cp):
    Cm, Cp = np.array(Cm), np.array(Cp)
    return np.corrcoef(Cm, Cp)[0, 1]

def geometric_mean_bias(Cm, Cp):
    Cm, Cp = np.array(Cm), np.array(Cp)
    Cm = Cm[Cm > 0]
    Cp = Cp[Cp > 0]
    return np.exp(np.mean(np.log(Cm)) - np.mean(np.log(Cp)))

def geometric_variance(Cm, Cp):
    Cm, Cp = np.array(Cm), np.array(Cp)
    mask = (Cm > 0) & (Cp > 0)
    return np.exp(np.mean((np.log(Cm[mask]) - np.log(Cp[mask])) ** 2))

def fraction_in_factor_of_2(Cm, Cp):
    Cm, Cp = np.array(Cm), np.array(Cp)
    ratio = Cp / Cm
    return np.mean((ratio >= 0.5) & (ratio <= 2))
