import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Set simulation parameters
N_simulations = 10000
np.random.seed(42) # For reproducibility

# ==========================================
# PART 1: MICRO-LEVEL (ALL VEHICLE TYPES)
# ==========================================

# --- 1A. The Grid Penalty (kg CO2 per km) ---
grid_emission_factor = np.random.triangular(0.45, 0.55, 0.70, N_simulations)

# Passenger Cars CO2
ev_efficiency_car = np.random.triangular(0.15, 0.19, 0.24, N_simulations)
co2_car_gas_base = np.random.normal(0.28, 0.03, N_simulations)
co2_car_gas_euro6 = np.random.normal(0.24, 0.02, N_simulations)
co2_car_ev = grid_emission_factor * ev_efficiency_car

# Buses CO2 (Heavy duty takes much more energy per km)
ev_efficiency_bus = np.random.triangular(1.0, 1.2, 1.5, N_simulations)
co2_bus_diesel_base = np.random.normal(1.1, 0.1, N_simulations)
co2_bus_diesel_euro6 = np.random.normal(0.95, 0.08, N_simulations)
co2_bus_ev = grid_emission_factor * ev_efficiency_bus

# --- 1B. The Pollution Swap (PM2.5 grams per pax-km) ---
bus_occ = np.random.triangular(10, 30, 60, N_simulations)
car_occ = np.random.uniform(1.1, 1.5, N_simulations)

# Cars PM2.5
pm25_car_gas_base = np.random.triangular(0.002, 0.005, 0.01, N_simulations) / car_occ
pm25_car_gas_euro6 = np.random.triangular(0.001, 0.002, 0.004, N_simulations) / car_occ
pm25_car_ev = np.random.triangular(0.00005, 0.0001, 0.0002, N_simulations) / car_occ # Near Zero

# Buses PM2.5
pm25_bus_diesel_base = np.random.triangular(0.05, 0.10, 0.20, N_simulations) / bus_occ
pm25_bus_diesel_euro6 = np.random.triangular(0.015, 0.03, 0.06, N_simulations) / bus_occ
pm25_bus_ev = np.random.triangular(0.002, 0.005, 0.01, N_simulations) / bus_occ 

# ==========================================
# PART 2: MACRO-LEVEL (ALL SCENARIOS IN Gg)
# Note: 1 Billion kg = 1,000 Gigagrams (Gg)
# ==========================================

# --- 2A. Sector GWP in Gg ---
gwp_baseline = np.random.triangular(2700, 2800, 2950, N_simulations)
gwp_s1 = np.random.triangular(2400, 2550, 2750, N_simulations)
gwp_s2 = np.random.triangular(2350, 2530, 2650, N_simulations)
gwp_s3 = np.random.triangular(2420, 2490, 2600, N_simulations)
gwp_s4 = np.random.triangular(380, 448, 550, N_simulations)

df_gwp = pd.DataFrame({
    'Baseline': gwp_baseline,
    'S1: 20% EVs': gwp_s1,
    'S2: Transit': gwp_s2,
    'S3: Euro 6': gwp_s3,
    'S4: 100% EVs': gwp_s4
})

# --- 2B. Sector Health in DALYs ---
dalys_baseline = np.random.triangular(2500, 2790, 3100, N_simulations)
dalys_s1 = np.random.triangular(2300, 2550, 2800, N_simulations)
dalys_s2 = np.random.triangular(2600, 3100, 3800, N_simulations)
dalys_s3 = np.random.triangular(2200, 2400, 2700, N_simulations)
dalys_s4 = np.random.triangular(350, 449, 600, N_simulations)

df_dalys = pd.DataFrame({
    'Baseline': dalys_baseline,
    'S1: 20% EVs': dalys_s1,
    'S2: Transit': dalys_s2,
    'S3: Euro 6': dalys_s3,
    'S4: 100% EVs': dalys_s4
})

# ==========================================
# PART 3: PLOTTING THE CAPSTONE GRAPHS
# ==========================================
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# FIGURE 1: MICRO-LEVEL (VEHICLE PHYSICS)
# ---------------------------------------------------------
fig1, axes1 = plt.subplots(1, 2, figsize=(18, 7))

# Plot 1: CO2 Density for ALL Vehicles
# Cars (Solid Lines)
sns.kdeplot(co2_car_gas_base, ax=axes1[0], fill=True, color='#d9534f', label='Baseline Gas Car')
sns.kdeplot(co2_car_gas_euro6, ax=axes1[0], fill=True, color='#f0ad4e', label='Euro 6 Gas Car')
sns.kdeplot(co2_car_ev, ax=axes1[0], fill=True, color='#5cb85c', label='EV Car')

# Buses (Dashed Lines - Further to the right due to high per-km emissions)
sns.kdeplot(co2_bus_diesel_base, ax=axes1[0], fill=False, color='#b52a27', linestyle='--', linewidth=2.5, label='Baseline Diesel Bus')
sns.kdeplot(co2_bus_diesel_euro6, ax=axes1[0], fill=False, color='#d18b28', linestyle='--', linewidth=2.5, label='Euro 6 Diesel Bus')
sns.kdeplot(co2_bus_ev, ax=axes1[0], fill=False, color='#3c8f3c', linestyle='--', linewidth=2.5, label='Electric Bus')

axes1[0].set_title('Uncertainty in WTW CO₂ Emissions (Per Vehicle-km)', fontsize=15, fontweight='bold')
axes1[0].set_xlabel('kg CO₂-eq per km', fontsize=13)
axes1[0].set_ylabel('Probability Density', fontsize=13)
axes1[0].legend(fontsize=10)

# Plot 2: PM2.5 Scatter for ALL Vehicles
axes1[1].scatter(bus_occ, pm25_bus_diesel_base, alpha=0.2, color='#d9534f', s=15, label='Baseline Diesel Bus')
axes1[1].scatter(bus_occ, pm25_bus_diesel_euro6, alpha=0.2, color='#f0ad4e', s=15, label='Euro 6 Diesel Bus')
axes1[1].scatter(bus_occ, pm25_bus_ev, alpha=0.3, color='#5cb85c', s=15, label='Electric Bus')

axes1[1].axhline(np.mean(pm25_car_gas_base), color='#d9534f', linestyle='dashed', linewidth=2, label='Avg Baseline Car')
axes1[1].axhline(np.mean(pm25_car_gas_euro6), color='#f0ad4e', linestyle='dashed', linewidth=2, label='Avg Euro 6 Car')
axes1[1].axhline(np.mean(pm25_car_ev), color='#5cb85c', linestyle='dashed', linewidth=2, label='Avg EV Car (Near Zero)')

axes1[1].set_title('The Pollution Swap: PM2.5 Toxicity vs. Occupancy', fontsize=15, fontweight='bold')
axes1[1].set_xlabel('Bus Occupancy (Passengers)', fontsize=13)
axes1[1].set_ylabel('PM2.5 emitted per passenger-km (grams)', fontsize=13)
axes1[1].legend(fontsize=10)
axes1[1].set_ylim(0, 0.015)

fig1.tight_layout()
plt.savefig('Figure1_Micro_All_Vehicles.png', dpi=300)

# ---------------------------------------------------------
# FIGURE 2: MACRO-LEVEL (ALL SCENARIOS IN Gg)
# ---------------------------------------------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(18, 7))
colors = ['#d9534f', '#f0ad4e', '#f0ad4e', '#f0ad4e', '#5cb85c']

sns.boxplot(data=df_gwp, ax=axes2[0], palette=colors, width=0.5, fliersize=2)
axes2[0].set_title('Probabilistic Global Warming Potential (GWP)', fontsize=15, fontweight='bold')
axes2[0].set_ylabel('Total GWP (Gg CO₂-eq)', fontsize=13)
axes2[0].tick_params(axis='x', rotation=15)
axes2[0].axhline(y=2450, color='gray', linestyle='--', alpha=0.7)
axes2[0].text(3.5, 2380, 'The Incremental Limit', color='gray', fontsize=11, fontstyle='italic')

sns.boxplot(data=df_dalys, ax=axes2[1], palette=colors, width=0.5, fliersize=2)
axes2[1].set_title('Probabilistic Human Health Burden (DALYs)', fontsize=15, fontweight='bold')
axes2[1].set_ylabel('Total Disability-Adjusted Life Years', fontsize=13)
axes2[1].tick_params(axis='x', rotation=15)

fig2.tight_layout()
plt.savefig('Figure2_Macro_Scenarios_Gg.png', dpi=300)

plt.show()

# ==========================================
# PART 4: PRINTING STATISTICAL INSIGHTS
# ==========================================
print("--- MICRO-LEVEL INSIGHTS ---")
percent_car_ev_better = np.sum(co2_car_gas_base > co2_car_ev) / N_simulations * 100
print(f"Probability EV Car is cleaner than Gas Car per km: {percent_car_ev_better:.1f}%")
percent_bus_ev_better = np.sum(co2_bus_diesel_base > co2_bus_ev) / N_simulations * 100
print(f"Probability EV Bus is cleaner than Diesel Bus per km: {percent_bus_ev_better:.1f}%")

swap_base = np.sum(pm25_bus_diesel_base > np.mean(pm25_car_gas_base)) / N_simulations * 100
print(f"Probability Baseline Bus is MORE toxic per pax than Baseline Car: {swap_base:.1f}%\n")

print("--- MACRO-LEVEL (ALL SCENARIOS) INSIGHTS ---")
prob_s1_fails = np.sum(gwp_s1 > 2700) / N_simulations * 100
print(f"Probability S1 (EVs) fails to reduce GWP below 2,700 Gg: {prob_s1_fails:.1f}%")
prob_macro_swap = np.sum(dalys_s2 > dalys_baseline) / N_simulations * 100
print(f"Probability S2 (Public Transit) INCREASES total national DALYs: {prob_macro_swap:.1f}%")