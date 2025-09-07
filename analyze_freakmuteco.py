import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# --- Configuration Parameters ---
taumin = -20.0
taumax = 112.0
dtau = 4.0

# --- Data Loading ---
prefix = "eco15"

try:
    mut = np.loadtxt(f"{prefix}/simu_EvoSimulation_Mutation_Info.csv", delimiter=',', skiprows=1)
    other = np.loadtxt(f"{prefix}/simu_EvoSimulation_Other_Info.csv", delimiter=',', skiprows=1, usecols=(0, 1, 2))
except FileNotFoundError as e:
    print(f"Error loading simulation files: {e}")
    mut = np.random.rand(10, 10)
    other = np.random.rand(100, 3) 
    other[:,0] = np.linspace(0, 112, 100)
    other = other[other[:,0].argsort()]

try:
    # NOTE: The file name was changed to muti_results.csv as per your provided code.
    muti = np.loadtxt("muti_results.csv", delimiter=',') 
    sbmat = np.loadtxt("sbmat_results.csv", delimiter=',')
    ancmat = np.loadtxt("ancmat_results.csv", delimiter=',')
except FileNotFoundError as e:
    print(f"Error loading inferred results files: {e}")
    # Using dummy data matching the logic in the provided script
    muti = np.random.rand(int(np.max(mut[:,8])+1), 5) if 'mut' in locals() else np.random.rand(10, 5)
    sbmat = np.random.rand(4, 133)
    ancmat = np.random.rand(4, 133)

# --- Data Processing ---
muta = np.zeros((mut.shape[0], 7))
muta[:, 0] = np.log(1 + mut[:, 0])
muta[:, 1] = mut[:, 5]
muta[:, 2] = mut[:, 8] + 1
muta[:, 3] = mut[:, 7]
muta[:, 4] = mut[:, 1]
muta[:, 5] = mut[:, 2]
muta[:, 6] = mut[:, 3]

sbtrue = interp1d(other[:, 0], np.log(1.0 + other[:, 1]), kind='linear', bounds_error=False, fill_value="extrapolate")
anctrue = interp1d(other[:, 0], other[:, 2], kind='linear', bounds_error=False, fill_value="extrapolate")

# --- Plotting Mean Fitness and Ancestor Fraction ---
plt.figure(figsize=(12, 5)) # Made the figure a bit wider to accommodate both plots
time = np.linspace(-20, 112, 133)
time_true = np.arange(0, taumax + dtau, dtau)
time_full = np.arange(1, taumax + 1)

# Plot 1: Mean Fitness (s_bar) vs. Time
plt.subplot(1, 2, 1)
# Note: your code uses sbmat[3, :], which is the 4th row. This is preserved.
plt.plot(time, sbmat[3, :], label=r'Inferred $\bar{s}(t)$') 
plt.plot(time_true, sbtrue(time_true), label=r'True $\bar{s}(t)$', linestyle='--')
plt.xlabel("Time")
plt.ylabel(r"Mean Fitness $\bar{s}(t)$")
plt.title("Mean Fitness Comparison")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlim(taumin, taumax)

# Plot 2: Ancestor Fraction vs. Time
plt.subplot(1, 2, 2)
# Note: your code uses ancmat[3, :], which is the 4th row. This is preserved.
plt.plot(time, ancmat[3, :], label="Inferred ancestor fraction") 
plt.plot(time_full, anctrue(time_full), label="True ancestor fraction", linestyle='--')
plt.xlabel("Time")
plt.ylabel("Ancestor Fraction")
plt.title("Ancestor Fraction Comparison")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlim(taumin, taumax)

plt.tight_layout()



# --- Preparing for Scatter Plots ---
indices = (muta[:, 2] - 1).astype(int)
mutia = muti[indices, :]
nz = mutia[:, 0] > 0.0
enz = nz & (muta[:, 4] == 1.0)
nenz = nz & (muta[:, 4] == 0.0)

# --- Calculate and Print Metrics ---
detection_fraction = np.sum(nz) / muta.shape[0]
print(f"Detection Fraction: {detection_fraction:.4f}")
mae_fitness = np.mean(np.abs(muta[nz, 0] - mutia[nz, 0]))
print(f"Mean Absolute Error (Fitness, s): {mae_fitness:.4f}")
mae_time = np.mean(np.abs(muta[nz, 1] - mutia[nz, 1]))
print(f"Mean Absolute Error (Establishment Time, tau): {mae_time:.4f}")


# ### MODIFIED SECTION ###

# --- Scatter Plots ---

# 1. Increase the size of the points
size_multiplier = 10.0  # Adjust this value to make dots bigger or smaller
emsizes = (np.log10(1.0 + muta[enz, 3])**2) / 8.0 * size_multiplier
nemsizes = (np.log10(1.0 + muta[nenz, 3])**2) / 8.0 * size_multiplier

# Helper function to create a single scatter plot (no changes needed here)
def make_scatter_plot(ax, x_true, y_inferred, x_true_ne, y_inferred_ne, s_eco, s_noeco, xlim, ylim, xlabel, ylabel):
    ax.scatter(x_true, y_inferred, s=s_eco, linewidths=0, alpha=0.4, c='blue', label='Ecology')
    ax.scatter(x_true_ne, y_inferred_ne, s=s_noeco, linewidths=0, alpha=0.4, c='red', label='No Ecology')
    ax.plot(xlim, ylim, color='black', linewidth=1, alpha=0.5, linestyle='--')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_aspect('equal', adjustable='box')

# 2. Combine the key scatter plots into a single figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Inferred vs. True Mutation Parameters", fontsize=16)

# Subplot 1: True s vs Inferred s
make_scatter_plot(axes[0], muta[enz, 0], mutia[enz, 0], muta[nenz, 0], mutia[nenz, 0],
                  emsizes, nemsizes, [0, 0.25], [0, 0.25], r'True $s_i$', r'Inferred $s_i$')

# Subplot 2: True tau vs Inferred tau
make_scatter_plot(axes[1], muta[enz, 1], mutia[enz, 1], muta[nenz, 1], mutia[nenz, 1],
                  emsizes, nemsizes, [taumin, taumax], [taumin, taumax], r'True $\tau$', r'Inferred $\tau$')

# Subplot 3: Effective Fitness s_e
# First, calculate the s_e values
true_se_eco = muta[enz, 0] + muta[enz, 6] * (1.0 - muta[enz, 5])
inferred_se_eco = mutia[enz, 0] + mutia[enz, 3] * (1.0 - mutia[enz, 2])
true_se_noeco = muta[nenz, 0] + muta[nenz, 6] * (1.0 - muta[nenz, 5])
inferred_se_noeco = mutia[nenz, 0] + mutia[nenz, 3] * (1.0 - mutia[nenz, 2])

make_scatter_plot(axes[2], true_se_eco, inferred_se_eco, true_se_noeco, inferred_se_noeco,
                  emsizes, nemsizes, [0, 0.7], [0, 0.7], r'True $s_e$', r'Inferred $s_e$')

# Create a single, shared legend for the entire figure
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.95))

plt.tight_layout(rect=[0, 0.03, 1, 0.9])


# ### NEWLY ADDED FIGURE ###
# Figure 2: Combined m and x_c plots
fig2, (ax_m, ax_xc) = plt.subplots(1, 2, figsize=(12, 6))
fig2.suptitle("Inferred vs. True Ecology Parameters", fontsize=16)

# Subplot 1 (g3): True m vs Inferred m
# Julia: muta[...,7], mutia[...,4] -> Python: muta[...,6], mutia[...,3]
make_scatter_plot(ax_m, muta[enz, 6], mutia[enz, 3], muta[nenz, 6], mutia[nenz, 3],
                  emsizes, nemsizes, [0, 2.1], [0, 2.1], r'True $m$', r'Inferred $m$')

# Subplot 2 (g4): True x_c vs Inferred x_c
# Julia: muta[...,6], mutia[...,3] -> Python: muta[...,5], mutia[...,2]
make_scatter_plot(ax_xc, muta[enz, 5], mutia[enz, 2], muta[nenz, 5], mutia[nenz, 2],
                  emsizes, nemsizes, [0.5, 1.0], [0.5, 1.0], r'True $x_c$', r'Inferred $x_c$')

# Create a shared legend for this figure as well
handles2, labels2 = ax_m.get_legend_handles_labels()
fig2.legend(handles2, labels2, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.95))
plt.tight_layout(rect=[0, 0.03, 1, 0.9])
plt.show()