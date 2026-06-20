import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Setup & Key Parameters
# ==========================================
n_trials = 10000
np.random.seed(42) # For reproducibility

# ==========================================
# 2. Define Probability Distributions
# ==========================================
# Baseline 2050 Emissions (Billion kg CO2-eq)
# Modeled as Normal distribution to account for GDP/Population growth variances
baseline_2050 = np.random.normal(loc=19.50, scale=0.9, size=n_trials)

# Mitigation Scenarios: Reductions in 2050 (Billion kg CO2-eq)
# Modeled as Triangular distributions (Min, Mode, Max) to reflect policy execution uncertainty

# Short-Term Measures (e.g., EVs, basic public transit)
# Target: 1.60. We assume it could underperform at 1.0 or overperform at 2.2
short_term_reduction = np.random.triangular(left=1.0, mode=1.60, right=2.2, size=n_trials)

# Mid-Term Measures (e.g., BRT Phase 2, Carbon Taxes, Alternative Fuels)
# Target: 1.20. Assume range 0.7 to 1.7
mid_term_reduction = np.random.triangular(left=0.7, mode=1.20, right=1.7, size=n_trials)

# Long-Term Measures (e.g., National electrified rail, full fleet modernization)
# Target: 1.80. High uncertainty due to timeline, assume range 1.0 to 2.8
long_term_reduction = np.random.triangular(left=1.0, mode=1.80, right=2.8, size=n_trials)

# ==========================================
# 3. Scenario Projections (Macro-Level Evaluation)
# ==========================================
# Calculate Total Reductions
total_reductions = short_term_reduction + mid_term_reduction + long_term_reduction

# Calculate Final Net Emissions for 2050
net_emissions_2050 = baseline_2050 - total_reductions

# ==========================================
# 4. Analysis & Visualization
# ==========================================
# Calculate statistical percentiles
mean_baseline = np.mean(baseline_2050)
mean_net = np.mean(net_emissions_2050)
p5_net = np.percentile(net_emissions_2050, 5)
p95_net = np.percentile(net_emissions_2050, 95)
mean_reduction = np.mean(total_reductions)

print("-" * 65)
print(f"MITIGATION SCENARIO UNCERTAINTY ANALYSIS 2050 ({n_trials} Trials)")
print("-" * 65)
print(f"Projected Baseline 2050 (No Action): {mean_baseline:.2f} 10³ Gg CO2-eq")
print(f"Expected Cumulative Reduction:       -{mean_reduction:.2f} 10³ Gg CO2-eq")
print("-" * 65)
print(f"PROJECTED NET EMISSIONS 2050:")
print(f"  Mean (Expected Value): {mean_net:.2f} 10³ Gg CO2-eq")
print(f"  5th Percentile (Aggressive Success): {p5_net:.2f} 10³ Gg CO2-eq")
print(f"  95th Percentile (Policy Underperformance): {p95_net:.2f} 10³ Gg CO2-eq")
print("-" * 65)

# Plotting the Distributions
plt.figure(figsize=(12, 6))

# Plot Baseline Distribution
sns.kdeplot(baseline_2050, color='grey', fill=True, alpha=0.3, label='Baseline 2050 (Business as Usual)')

# Plot Net Emissions Distribution
sns.kdeplot(net_emissions_2050, color='forestgreen', fill=True, alpha=0.6, label='Net Emissions 2050 (With All Mitigations)')

# Add markers for statistical significance on the Net Emissions
plt.axvline(mean_net, color='darkgreen', linestyle='dashed', linewidth=2, label=f'Mean Net: {mean_net:.2f}')
plt.axvline(p5_net, color='lightgreen', linestyle='dotted', linewidth=2, label=f'5th %: {p5_net:.2f}')
plt.axvline(p95_net, color='orange', linestyle='dotted', linewidth=2, label=f'95th %: {p95_net:.2f}')

plt.title('Monte Carlo Simulation: 2050 Scenario Projections vs. Baseline', fontsize=14)
plt.xlabel('10³ Gg CO₂-Equivalent', fontsize=12)
plt.ylabel('Probability Density', fontsize=12)
plt.legend(loc='upper right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()