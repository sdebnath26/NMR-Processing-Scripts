import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sim_df = pd.read_csv("/mnt/data/2M.csv")

# Find the isotropic-shift column automatically
shift_col = None
for c in sim_df.columns:
    if "shift" in c.lower():
        shift_col = c
        break

if shift_col is None:
    raise ValueError("Could not find an isotropic-shift column in 2M.csv")

shifts = pd.to_numeric(sim_df[shift_col], errors="coerce").dropna().to_numpy()

exp = pd.read_csv("/mnt/data/2p0_6Li_DP_processed.csv")

x_exp = pd.to_numeric(exp.iloc[:, 0], errors="coerce").to_numpy()
y_exp = pd.to_numeric(exp.iloc[:, 1], errors="coerce").to_numpy()

mask_exp = np.isfinite(x_exp) & np.isfinite(y_exp)
x_exp = x_exp[mask_exp]
y_exp = y_exp[mask_exp]

# Set Voigt parameters
fwhm = 0.3
sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))   # Gaussian sigma
gamma = fwhm / 2.0                            # Lorentzian HWHM
eta = 0.0                                     # Gaussian-dominated

#Define line-shape functions

def gaussian(x, x0, sigma):
    return np.exp(-0.5 * ((x - x0) / sigma) ** 2)

def lorentzian(x, x0, gamma):
    return gamma**2 / ((x - x0) ** 2 + gamma**2)

def pseudo_voigt(x, x0, sigma, gamma, eta):
    return eta * lorentzian(x, x0, gamma) + (1 - eta) * gaussian(x, x0, sigma)


# Build simulated spectrum from isotropic shifts
x_sim = np.linspace(shifts.min() - 2.0, shifts.max() + 2.0, 4000)
y_sim = np.zeros_like(x_sim)

for s in shifts:
    y_sim += pseudo_voigt(x_sim, s, sigma, gamma, eta)

# Average over all environments
y_sim /= len(shifts)

# Align simulated peak to experimental peak
x_exp_peak = x_exp[np.argmax(y_exp)]
x_sim_peak = x_sim[np.argmax(y_sim)]

shift_ppm = x_exp_peak - x_sim_peak
x_sim_shifted = x_sim + shift_ppm

# HEIGHT MATCH
scale_height = y_exp.max() / y_sim.max()
y_height = y_sim * scale_height

#  AREA MATCH
order_exp = np.argsort(x_exp)
order_sim = np.argsort(x_sim_shifted)

area_exp = np.trapz(y_exp[order_exp], x_exp[order_exp])
area_sim = np.trapz(y_sim[order_sim], x_sim_shifted[order_sim])

scale_area = area_exp / area_sim
y_area = y_sim * scale_area

print(f"Experimental area: {area_exp:.12f}")
print(f"Simulated area before scaling: {area_sim:.12f}")
print(f"Height scale factor: {scale_height:.12f}")
print(f"Area scale factor: {scale_area:.12f}")
print(f"Peak alignment shift applied: {shift_ppm:.12f} ppm")

plt.figure(figsize=(8, 5))
plt.plot(x_exp, y_exp, label="Experimental 2M")
plt.plot(x_sim_shifted, y_height, label="Simulated Voigt (height)")
plt.gca().invert_xaxis()
plt.xlabel("Chemical Shift (ppm)")
plt.ylabel("Intensity")
plt.title("2M Height Match")
plt.legend()
plt.tight_layout()
plt.show()

# Plot area-matched overlay
plt.figure(figsize=(8, 5))
plt.plot(x_exp, y_exp, label="Experimental 2M")
plt.plot(x_sim_shifted, y_area, label="Simulated Voigt (area)")
plt.gca().invert_xaxis()
plt.xlabel("Chemical Shift (ppm)")
plt.ylabel("Intensity")
plt.title("2M Area Match")
plt.legend()
plt.tight_layout()
plt.show()
