from datetime import datetime

from lifetime_functions_new import run_lifetime_analysis, plot_results

# ===== INPUTS =====
# File names (they are written to output/data/ and REPLACED on every run)
output_files = {
    "latest": "lifetime_latest_prediction.csv",
    "ecss": "lifetime_ecss.csv",
    "montecarlo": "lifetime_montecarlo.csv"
}
summary_output = "lifetime_summary.csv"
table_output = "lifetime_by_orbit.csv"   # PRINCIPAL OUTPUT: lifetime per orbit x launch month

# Orbit grid. Every combination of the three lists is run for every launch date.
semi_major_axes = [6800.0, 6810.0, 6820.0, 6830.0, 6840.0]   # km, e.g. [6830.0, 6850.0, 6870.0, 6895.0, 6915.0]  (altitude = a - 6378.137 km)
eccentricities = [0.0]       # e.g. [0.0, 0.015]
inclinations = [60.0]        # deg, e.g. [50.0, 60.0, 70.0]

# Launch epochs: the 1st of every month of 2028 (12 scenarios)
begin_dates = [datetime(2028, month, 1) for month in range(1, 13)]

spacecraft_area = 0.02725090
spacecraft_mass = 2.2
drag_coefficient = 2.2
reflectivity_coefficient = 1.2

montecarlo_cycles = 5

# Which OSCAR solar-activity scenarios to run: "latest", "ecss", "montecarlo"
scenarios_to_run = ["latest", "ecss", "montecarlo"]

# Requirement check shown in the table (ESSB-ST-U-007: lifetime under 5 years)
lifetime_limit_yrs = 5.0

# ===== CONTROL FLAGS =====
RUN_ANALYSIS = True      # Run OSCAR simulation (replaces the CSVs in output/data/)
PLOT_RESULTS = False     # Heatmap from the summary CSV (not needed for the main table)

# ===== MAIN =====
if __name__ == "__main__":
    if RUN_ANALYSIS:
        run_lifetime_analysis(
            semi_major_axes=semi_major_axes,
            eccentricities=eccentricities,
            inclinations=inclinations,
            begin_dates=begin_dates,
            output_files=output_files,
            summary_output=summary_output,
            table_output=table_output,
            spacecraft_area=spacecraft_area,
            spacecraft_mass=spacecraft_mass,
            drag_coefficient=drag_coefficient,
            reflectivity_coefficient=reflectivity_coefficient,
            montecarlo_cycles=montecarlo_cycles,
            scenarios_to_run=scenarios_to_run,
            lifetime_limit_yrs=lifetime_limit_yrs,
        )

    if PLOT_RESULTS:
        plot_results(lifetime_vs_epoch=False, lifetime_heatmap=True)