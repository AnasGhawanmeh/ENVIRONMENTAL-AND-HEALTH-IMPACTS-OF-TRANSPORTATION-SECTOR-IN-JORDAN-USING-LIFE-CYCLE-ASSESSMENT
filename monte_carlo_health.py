import numpy as np
import matplotlib.pyplot as plt
import seaborn as pd
import pandas as pd
import seaborn as sns

# Set simulation parameters
N_simulations = 10000
np.random.seed(42)

# ==========================================
# 1. SIMULATING SECTOR GWP (Gigagrams / Gg CO2-eq)
# Triangular Distribution: (Optimistic, Most Likely, Pessimistic)
# Note: 1 Billion kg = 1000 Gg
# ==========================================

# Baseline (2800 Gg CO2)
gwp_baseline = np.random.triangular(2700, 2800, 2950, N_simulations)

# Scenario 1: 20% EVs (Grid Penalty causes wide variance)
gwp_s1 = np.random.triangular(2400, 2550, 2750, N_simulations)

# Scenario 2: Public Transit (Varies based on bus ridership)
gwp_s2 = np.random.triangular(2350, 2530, 2650, N_simulations)

# Scenario 3: Euro 6 Standards (Varies by refinery efficiency)
gwp_s3 = np.random.triangular(2420, 2490, 2600, N_simulations)

# Scenario 4: 100% EVs (Massive drop, variance from aviation/residual grid)
gwp_s4 = np.random.triangular(380, 448, 550, N_simulations)

# Combine GWP into a DataFrame
df_gwp = pd.DataFrame({
    'Baseline': gwp_baseline,
    'S1: 20% EVs': gwp_s1,
    'S2: Public Transit': gwp_s2,
    'S3: Euro 6 Stds': gwp_s3,
    'S4: 100% EVs': gwp_s4
})

# ==========================================
# 2. SIMULATING HUMAN HEALTH (DALYs)
# ==========================================

# Baseline
dalys_baseline = np.random.triangular(2500, 2790, 3100, N_simulations)

# Scenario 1: 20% EVs (Shifts some pollution away from streets)
dalys_s1 = np.random.triangular(2300, 2550, 2800, N_simulations)

# Scenario 2: Public Transit (The Pollution Swap! Massive right-tail risk)
dalys_s2 = np.random.triangular(2600, 3100, 3800, N_simulations)

# Scenario 3: Euro 6 Standards (Filters help, but non-exhaust PM remains)
dalys_s3 = np.random.triangular(2200, 2400, 2700, N_simulations)

# Scenario 4: 100% EVs (Almost eliminates localized exhaust)
dalys_s4 = np.random.triangular(350, 449, 600, N_simulations)

# Combine DALYs into a DataFrame
df_dalys = pd.DataFrame({
    'Baseline': dalys_baseline,
    'S1: 20% EVs': dalys_s1,
    'S2: Public Transit': dalys_s2,
    'S3: Euro 6 Stds': dalys_s3,
    'S4: 100% EVs': dalys_s4
})

# ==========================================
# 3. PLOTTING THE CAPSTONE GRAPHS
# ==========================================
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Custom Colors: Red for Baseline, Yellow/Orange for incremental, Green for Full EV
colors = ['#d9534f', '#f0ad4e', '#f0ad4e', '#f0ad4e', '#5cb85c']

# --- Plot 1: GWP Boxplot ---
sns.boxplot(data=df_gwp, ax=axes[0], palette=colors, width=0.5, fliersize=2)
axes[0].set_title('Probabilistic Global Warming Potential (GWP)', fontsize=15, fontweight='bold')
axes[0].set_ylabel('Total GWP (Gg CO2-eq)', fontsize=13)
axes[0].tick_params(axis='x', rotation=15, labelsize=11)

# Add a dashed line to show the "Incremental Trap"
axes[0].axhline(y=2450, color='gray', linestyle='--', alpha=0.7)
axes[0].text(3.5, 2380, 'The Incremental Limit', color='gray', fontsize=11, fontstyle='italic')

# --- Plot 2: Health DALYs Boxplot ---
sns.boxplot(data=df_dalys, ax=axes[1], palette=colors, width=0.5, fliersize=2)
axes[1].set_title('Probabilistic Human Health Burden (DALYs)', fontsize=15, fontweight='bold')
axes[1].set_ylabel('Total Disability-Adjusted Life Years', fontsize=13)
axes[1].tick_params(axis='x', rotation=15, labelsize=11)

plt.tight_layout()
plt.savefig('Monte_Carlo_All_Scenarios_Gg.png', dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# 4. PRINTING STATISTICAL PROBABILITIES
# ==========================================
print("--- COMPREHENSIVE MONTE CARLO RESULTS (10,000 Iterations) ---")

# Calculate probability that S1, S2, S3 fail to beat the baseline significantly
prob_s1_fails = np.sum(gwp_s1 > 2700) / N_simulations * 100
print(f"Probability S1 (EVs) fails to reduce GWP below 2,700 Gg due to Grid Penalty: {prob_s1_fails:.1f}%")

prob_swap = np.sum(dalys_s2 > dalys_baseline) / N_simulations * 100
print(f"Probability S2 (Public Transit) causes MORE health damage than Baseline (Pollution Swap): {prob_swap:.1f}%")

prob_s4_success = np.sum(gwp_s4 < 500) / N_simulations * 100
print(f"Probability S4 (100% EVs) successfully reduces GWP below 500 Gg CO2: {prob_s4_success:.1f}%")