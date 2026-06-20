import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Setup & Key Parameters
# ==========================================
n_trials = 10000

# Fleet data for 2022 
n_gasoline = 1117266
n_hybrid = 225000
n_diesel = 475000

# Emission Factors (Approximate kg CO2 per liter of fuel)
ef_gasoline = 2.31 
ef_diesel = 2.68 

# ==========================================
# 2. Define Probability Distributions (Micro-Level)
# ==========================================
np.random.seed(42) # For reproducibility

# Fuel Economy (km/liter) - Modeled as Uniform Distributions based on study ranges
mpg_gasoline = np.random.uniform(12, 14, n_trials)
mpg_hybrid = np.random.uniform(18, 22, n_trials)
mpg_diesel = np.random.uniform(4, 6, n_trials)

# Annual Mileage (km/year) - Modeled as Normal Distributions 
# (Assuming a ~10% standard deviation around the study's average)
vkm_gasoline = np.random.normal(16000, 1600, n_trials)
vkm_hybrid = np.random.normal(16000, 1600, n_trials)
vkm_diesel = np.random.normal(33000, 3300, n_trials)

# ==========================================
# 3. Micro-Level Stochastic Evaluation
# ==========================================
# Calculate annual fuel consumption per vehicle (Liters)
fuel_per_veh_gas = vkm_gasoline / mpg_gasoline
fuel_per_veh_hyb = vkm_hybrid / mpg_hybrid
fuel_per_veh_dsl = vkm_diesel / mpg_diesel

# ==========================================
# 4. Macro-Level Stochastic Evaluation
# ==========================================
# Calculate total fleet fuel consumption (Liters)
total_fuel_gas = fuel_per_veh_gas * n_gasoline
total_fuel_hyb = fuel_per_veh_hyb * n_hybrid
total_fuel_dsl = fuel_per_veh_dsl * n_diesel

# Convert fuel consumption to Carbon Dioxide Emissions (Billion kg CO2-eq)
co2_gas = (total_fuel_gas * ef_gasoline) / 1e9
co2_hyb = (total_fuel_hyb * ef_gasoline) / 1e9
co2_dsl = (total_fuel_dsl * ef_diesel) / 1e9

# Total Fleet Macro Emissions
total_macro_emissions = co2_gas + co2_hyb + co2_dsl

# ==========================================
# 5. Analysis & Visualization
# ==========================================
# Calculate statistical percentiles (90% Confidence Interval)
mean_emissions = np.mean(total_macro_emissions)
p5_emissions = np.percentile(total_macro_emissions, 5)
p95_emissions = np.percentile(total_macro_emissions, 95)

print("-" * 50)
print(f"MACRO-LEVEL UNCERTAINTY ANALYSIS ({n_trials} Trials)")
print("-" * 50)
print(f"Mean Total CO2 Emissions: {mean_emissions:.2f} 10³ Gg CO2-eq")
print(f"5th Percentile (Best Case):  {p5_emissions:.2f} 10³ Gg CO2-eq")
print(f"95th Percentile (Worst Case): {p95_emissions:.2f} 10³ Gg CO2-eq")
print("-" * 50)

# Plotting the Distribution
plt.figure(figsize=(10, 6))
sns.histplot(total_macro_emissions, bins=50, kde=True, color='teal')
plt.axvline(mean_emissions, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_emissions:.2f}')
plt.axvline(p5_emissions, color='orange', linestyle='dotted', linewidth=2, label=f'5th %: {p5_emissions:.2f}')
plt.axvline(p95_emissions, color='orange', linestyle='dotted', linewidth=2, label=f'95th %: {p95_emissions:.2f}')

plt.title('Monte Carlo Simulation: Total Fleet CO₂ Emissions (2022 Baseline)', fontsize=14)
plt.xlabel('Total Emissions (10³ Gg CO₂-eq)', fontsize=12)
plt.ylabel('Frequency (Number of Trials)', fontsize=12)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()