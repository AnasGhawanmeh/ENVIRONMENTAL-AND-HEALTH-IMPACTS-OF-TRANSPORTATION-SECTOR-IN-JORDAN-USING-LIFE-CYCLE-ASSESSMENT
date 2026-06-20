import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Setup & Key Parameters
# ==========================================
n_trials = 10000
np.random.seed(42) # For reproducibility

# Demographic & Baseline Health Parameters (Proxy values for 2020/2022)
# y0_pop represents (Baseline mortality rate * Exposed population)
# We calibrate this proxy to target the ~3,700 baseline deaths mentioned for 2020
y0_pop = 15000 
life_expectancy_loss = 14.2 # Average Years of Life Lost (L_age) per premature death

# ==========================================
# 2. Define Probability Distributions (Uncertainty Inputs)
# ==========================================
# PM2.5 Concentration (z): Modeled as a Normal Distribution around 20 µg/m³
# The document notes outdoor concentrations hover around 20 µg/m3[cite: 230].
z_pm25 = np.random.normal(loc=20.0, scale=2.5, size=n_trials)

# IER Function Parameters (alpha, beta, gamma, zcf) [cite: 162, 166]
# NOTE: These are representative parameters for cardiovascular/respiratory disease.
# Replace these with your specific GBD parameters for IHD, Stroke, COPD, etc.
alpha = np.random.uniform(0.2, 0.4, n_trials)  
beta = np.random.uniform(0.03, 0.05, n_trials) 
gamma = np.random.uniform(0.8, 1.2, n_trials)  
zcf = 5.8 # Counterfactual concentration (theoretical minimum risk) [cite: 165]

# ==========================================
# 3. Health Impact Calculations (Based on LEAP-IBC Methodology)
# ==========================================

# Step 1: Calculate Relative Risk (RR) using the Integrated Exposure-Response (IER) function
# Formula: RR = 1 + alpha * (1 - e^(-beta * (z - zcf)^gamma)) 
# We use np.where to ensure we don't calculate risk below the counterfactual concentration (zcf)
relative_risk = np.where(
    z_pm25 > zcf,
    1 + alpha * (1 - np.exp(-beta * np.power(z_pm25 - zcf, gamma))),
    1.0 # No excess risk if PM2.5 is below zcf [cite: 165]
)

# Step 2: Calculate Premature Mortality (Delta Mort)
# Formula: Delta Mort = y0 * Pop * ((RR - 1) / RR) 
premature_deaths = y0_pop * ((relative_risk - 1) / relative_risk)

# Step 3: Calculate Years of Life Lost (YLL)
# Formula: YLL = Delta Mort * L_age [cite: 181]
yll = premature_deaths * life_expectancy_loss

# ==========================================
# 4. Analysis & Visualization
# ==========================================
# Calculate statistical percentiles (90% Confidence Interval)
mean_deaths = np.mean(premature_deaths)
p5_deaths = np.percentile(premature_deaths, 5)
p95_deaths = np.percentile(premature_deaths, 95)

mean_yll = np.mean(yll)
p5_yll = np.percentile(yll, 5)
p95_yll = np.percentile(yll, 95)

print("-" * 60)
print(f"HEALTH IMPACT UNCERTAINTY ANALYSIS ({n_trials} Trials)")
print("-" * 60)
print(f"Projected Premature Deaths:")
print(f"  Mean: {mean_deaths:,.0f} fatalities")
print(f"  90% CI: [{p5_deaths:,.0f} - {p95_deaths:,.0f}] fatalities")
print(f"\nProjected Years of Life Lost (YLL):")
print(f"  Mean: {mean_yll:,.0f} years")
print(f"  90% CI: [{p5_yll:,.0f} - {p95_yll:,.0f}] years")
print("-" * 60)

# Plotting the Distribution of Premature Deaths
plt.figure(figsize=(12, 5))

# Subplot 1: Premature Deaths
plt.subplot(1, 2, 1)
sns.histplot(premature_deaths, bins=50, kde=True, color='crimson')
plt.axvline(mean_deaths, color='black', linestyle='dashed', linewidth=2, label=f'Mean: {mean_deaths:.0f}')
plt.axvline(p5_deaths, color='orange', linestyle='dotted', linewidth=2, label=f'5th %: {p5_deaths:.0f}')
plt.axvline(p95_deaths, color='orange', linestyle='dotted', linewidth=2, label=f'95th %: {p95_deaths:.0f}')
plt.title('Distribution of Premature Deaths (PM2.5)', fontsize=12)
plt.xlabel('Number of Fatalities', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.legend()
plt.grid(alpha=0.3)

# Subplot 2: Years of Life Lost (YLL)
plt.subplot(1, 2, 2)
sns.histplot(yll, bins=50, kde=True, color='purple')
plt.axvline(mean_yll, color='black', linestyle='dashed', linewidth=2, label=f'Mean: {mean_yll:.0f}')
plt.axvline(p5_yll, color='orange', linestyle='dotted', linewidth=2, label=f'5th %: {p5_yll:.0f}')
plt.axvline(p95_yll, color='orange', linestyle='dotted', linewidth=2, label=f'95th %: {p95_yll:.0f}')
plt.title('Distribution of Years of Life Lost (YLL)', fontsize=12)
plt.xlabel('Years of Life Lost', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()