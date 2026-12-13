import os
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

# Earth equatorial radius used only to convert semi-major axis -> altitude in the output table
EARTH_RADIUS_KM = 6378.137

SCENARIO_ORDER = ["latest", "ecss", "montecarlo"]
LONG_COLUMNS = ["Date", "SemiMajorAxis_km", "Eccentricity", "Inclination_deg", "Lifetime_yrs"]
SUMMARY_COLUMNS = ["Scenario", "SemiMajorAxis_km", "Eccentricity", "Inclination_deg",
                   "MedianLifetime_yrs", "MinLifetime_yrs", "MaxLifetime_yrs"]


def _scenario_definitions(montecarlo_cycles):
    """OSCAR solar/geomagnetic activity scenarios (ids as used in the original script)."""
    return {
        "latest": {"solarAndGeomagneticActivityScenario": 1},
        "ecss": {"solarAndGeomagneticActivityScenario": 4},
        "montecarlo": {"solarAndGeomagneticActivityScenario": 5,
                       "monteCarloSamplingCycles": montecarlo_cycles},
    }


def _key(sma, ecc, inc, date):
    return (round(float(sma), 6), round(float(ecc), 6), round(float(inc), 6), date)


def run_lifetime_analysis(
    semi_major_axes,
    eccentricities,
    inclinations,
    begin_dates,
    output_files,
    summary_output,
    table_output,
    spacecraft_area,
    spacecraft_mass,
    drag_coefficient,
    reflectivity_coefficient,
    montecarlo_cycles,
    scenarios_to_run=("latest", "ecss", "montecarlo"),
    lifetime_limit_yrs=5.0,
):
    """Run OSCAR for every (SMA, ecc, inc, begin date) in every requested solar scenario.

    Every call REPLACES the output files in output/data/ (nothing is appended or skipped),
    so the files always describe exactly the last run.

    Principal output: <table_output> (lifetime_by_orbit.csv) - one row per
    (scenario, SMA/altitude, ecc, inc) with the lifetime for every begin date side by side.
    """
    from drama import oscar  # imported here so plotting works on a machine without DRAMA

    data_dir = os.path.join("output", "data")
    os.makedirs(data_dir, exist_ok=True)
    output_files = {k: os.path.join(data_dir, os.path.basename(p)) for k, p in output_files.items()}
    summary_output = os.path.join(data_dir, os.path.basename(summary_output))
    table_output = os.path.join(data_dir, os.path.basename(table_output))

    all_scenarios = _scenario_definitions(montecarlo_cycles)
    unknown = [s for s in scenarios_to_run if s not in all_scenarios]
    if unknown:
        raise ValueError(f"Unknown scenario(s) {unknown}; choose from {list(all_scenarios)}")
    scenarios = {s: all_scenarios[s] for s in SCENARIO_ORDER if s in scenarios_to_run}

    begin_dates = [pd.Timestamp(d).to_pydatetime() for d in begin_dates]
    expected = {_key(a, e, i, d.date())
                for a, e, i, d in itertools.product(semi_major_axes, eccentricities, inclinations, begin_dates)}
    n_cases = len(expected)

    # === Replace old outputs up front, so nothing from an earlier run can survive ===
    for scenario_key in all_scenarios:
        pd.DataFrame(columns=LONG_COLUMNS).to_csv(output_files[scenario_key], index=False)
    pd.DataFrame(columns=SUMMARY_COLUMNS).to_csv(summary_output, index=False)

    print(
        f"Grid: {len(semi_major_axes)} SMA x {len(eccentricities)} ecc x {len(inclinations)} inc "
        f"x {len(begin_dates)} begin dates = {n_cases} cases per scenario, "
        f"{n_cases * len(scenarios)} OSCAR runs in total ({', '.join(scenarios)})."
    )

    records = []  # (scenario, date, sma, ecc, inc, lifetime)

    # === Run OSCAR for each solar scenario ===
    for scenario_key, scenario_config in scenarios.items():
        try:
            config = {
                "semiMajorAxis": semi_major_axes,
                "eccentricity": eccentricities,
                "inclination": inclinations,
                "rightAscensionOfTheAscendingNode": 20,
                "argumentOfPerigee": 0,
                "meanAnomaly": 0,
                "spacecraftCrossSectionArea": spacecraft_area,
                "spacecraftMass": spacecraft_mass,
                "dragCoefficient": drag_coefficient,
                "reflectivityCoefficient": reflectivity_coefficient,
                "beginDate": begin_dates,
            }
            config.update(scenario_config)

            print(f"\nRunning '{scenario_key}' scenario ({n_cases} cases)...")
            results = oscar.run(config)

            if not results or "results" not in results:
                print(f"No results returned for {scenario_key}")
                continue

            scenario_rows = []
            total = len(results["results"])
            for idx, res in enumerate(results["results"], start=1):
                if not isinstance(res, dict) or "config" not in res:
                    continue
                cfg = res["config"]
                lifetime = res.get("lifetime")
                if lifetime is None or not np.isfinite(lifetime):
                    print(f"[{idx}/{total}] {scenario_key} | no lifetime returned for {cfg}")
                    continue

                bdate = pd.Timestamp(cfg["beginDate"]).date()
                scenario_rows.append((bdate, cfg["semiMajorAxis"], cfg["eccentricity"],
                                      cfg["inclination"], float(lifetime)))
                print(
                    f"[{idx}/{total}] {scenario_key} | SMA={cfg['semiMajorAxis']} km | "
                    f"Ecc={cfg['eccentricity']} | Inc={cfg['inclination']} deg | "
                    f"BeginDate={bdate} | Lifetime={lifetime:.2f} yrs"
                )

            # Write this scenario's file immediately (replaces the old one), so a later crash loses nothing
            scenario_rows.sort(key=lambda r: (r[3], r[2], r[1], r[0]))
            df_long = pd.DataFrame(scenario_rows, columns=LONG_COLUMNS)
            df_long["Lifetime_yrs"] = df_long["Lifetime_yrs"].round(3)
            df_long.to_csv(output_files[scenario_key], index=False)

            got = {_key(r[1], r[2], r[3], r[0]) for r in scenario_rows}
            missing = sorted(expected - got)
            if missing:
                shown = ", ".join(f"(a={m[0]:g}, e={m[1]:g}, i={m[2]:g}, {m[3]})" for m in missing[:5])
                print(f"WARNING: '{scenario_key}' is missing {len(missing)} of {n_cases} cases "
                      f"(left blank in the table). First few: {shown}")

            records.extend((scenario_key,) + r for r in scenario_rows)

        except Exception as e:
            print(f"Error for {scenario_key}: {e}")

    if not records:
        print("No results at all - lifetime_by_orbit.csv and lifetime_summary.csv were not filled.")
        return

    df = pd.DataFrame(records, columns=["Scenario"] + LONG_COLUMNS)
    df["Scenario"] = pd.Categorical(df["Scenario"], categories=SCENARIO_ORDER, ordered=True)

    # === Summary CSV (median/min/max over the begin dates; same columns as before) ===
    grp = df.groupby(["Scenario", "SemiMajorAxis_km", "Eccentricity", "Inclination_deg"], observed=True)["Lifetime_yrs"]
    summary = grp.agg(MedianLifetime_yrs="median", MinLifetime_yrs="min", MaxLifetime_yrs="max").reset_index()
    summary = summary.sort_values(["Scenario", "Inclination_deg", "Eccentricity", "SemiMajorAxis_km"])
    summary.round(3).to_csv(summary_output, index=False)

    # === PRINCIPAL OUTPUT: lifetime for every altitude / eccentricity / inclination ===
    ids = ["Scenario", "SemiMajorAxis_km", "Eccentricity", "Inclination_deg"]
    wide = df.pivot_table(index=ids, columns="Date", values="Lifetime_yrs", aggfunc="first", observed=True)
    date_cols = list(wide.columns)
    wide.columns = [f"Lifetime_{d:%Y-%m-%d}_yrs" for d in date_cols]
    lifetime_cols = list(wide.columns)
    wide = wide.reset_index()

    sma = wide["SemiMajorAxis_km"]
    ecc = wide["Eccentricity"]
    wide.insert(2, "Altitude_km", (sma - EARTH_RADIUS_KM).round(3))
    wide.insert(3, "PerigeeAltitude_km", (sma * (1 - ecc) - EARTH_RADIUS_KM).round(3))
    wide.insert(4, "ApogeeAltitude_km", (sma * (1 + ecc) - EARTH_RADIUS_KM).round(3))

    vals = wide[lifetime_cols]
    wide["Min_yrs"] = vals.min(axis=1)
    wide["Median_yrs"] = vals.median(axis=1)
    wide["Max_yrs"] = vals.max(axis=1)
    worst_idx = vals.fillna(-np.inf).values.argmax(axis=1)
    wide["WorstBeginDate"] = [date_cols[j].strftime("%Y-%m-%d") for j in worst_idx]
    n_missing = vals.isna().sum(axis=1)
    wide["MissingCases"] = n_missing
    limit_col = f"AllDates_under_{lifetime_limit_yrs:g}yr"
    wide[limit_col] = np.where(n_missing > 0, "INCOMPLETE",
                               np.where(wide["Max_yrs"] < lifetime_limit_yrs, "YES", "NO"))

    wide = wide.sort_values(["Scenario", "Inclination_deg", "Eccentricity", "SemiMajorAxis_km"])
    for c in lifetime_cols + ["Min_yrs", "Median_yrs", "Max_yrs"]:
        wide[c] = wide[c].round(3)
    wide.to_csv(table_output, index=False)

    print(f"\nPrincipal output written: {table_output} ({len(wide)} rows)")
    show = ["Scenario", "Altitude_km", "Eccentricity", "Inclination_deg",
            "Min_yrs", "Median_yrs", "Max_yrs", "WorstBeginDate", limit_col]
    print(wide[show].to_string(index=False, max_rows=60))



def plot_results(lifetime_vs_epoch=False, lifetime_heatmap=False):
    # === Define directories ===
    data_dir = "output/data"
    output_dir_epoch = "output/figures/lifetime_vs_epoch"
    output_dir_heatmap = "output/figures/lifetime_heatmaps"
    os.makedirs(output_dir_epoch, exist_ok=True)
    os.makedirs(output_dir_heatmap, exist_ok=True)

    # === File paths ===
    files = {
        "latest": os.path.join(data_dir, "lifetime_latest_prediction.csv"),
        "ecss": os.path.join(data_dir, "lifetime_ecss.csv"),
        "montecarlo": os.path.join(data_dir, "lifetime_montecarlo.csv")
    }
    summary_file = os.path.join(data_dir, "lifetime_summary.csv")

    # === Color settings ===
    scenario_colors = {
        "latest": "#1f77b4",      # blue
        "ecss": "#ff7f0e",        # orange
        "montecarlo": "#2ca02c"   # green
    }

    # ----------------------------------------------------------------------
    # 1️⃣ LIFETIME VS EPOCH PLOTS
    # ----------------------------------------------------------------------
    if lifetime_vs_epoch:
        print("Generating lifetime vs epoch plots...")

        data = {}
        for scenario, path in files.items():
            if not os.path.isfile(path):
                print(f"Warning: {path} not found, skipping {scenario}")
                continue
            df = pd.read_csv(path, parse_dates=["Date"])
            data[scenario] = df

        if not os.path.isfile(summary_file):
            print(f"Warning: summary file not found at {summary_file}")
            return
        summary = pd.read_csv(summary_file)

        combos = sorted({
            (float(row["SemiMajorAxis_km"]),
             float(row["Eccentricity"]),
             float(row["Inclination_deg"]))
            for df in data.values() for _, row in df.iterrows()
        })

        for (sma, ecc, inc) in combos:
            plt.figure(figsize=(8, 5))
            plt.title(f"Lifetime vs Epoch\nSMA={sma:.0f} km | Ecc={ecc} | Inc={inc}°")

            for scenario, df in data.items():
                subset = df[
                    (df["SemiMajorAxis_km"] == sma) &
                    (df["Eccentricity"] == ecc) &
                    (df["Inclination_deg"] == inc)
                ].sort_values("Date")

                if subset.empty:
                    continue

                color = scenario_colors.get(scenario, None)

                # Solid lifetime curve
                plt.plot(
                    subset["Date"], subset["Lifetime_yrs"],
                    label=f"{scenario} (data)",
                    color=color,
                    linewidth=1.8
                )

                # Dashed median line with same color
                median_row = summary[
                    (summary["Scenario"] == scenario) &
                    (summary["SemiMajorAxis_km"] == sma) &
                    (summary["Eccentricity"] == ecc) &
                    (summary["Inclination_deg"] == inc)
                ]
                if not median_row.empty:
                    med_val = median_row["MedianLifetime_yrs"].values[0]
                    plt.axhline(
                        med_val, linestyle="--", alpha=0.8,
                        color=color,
                        linewidth=1.5,
                        label=f"{scenario} median = {med_val:.2f} yr"
                    )

            plt.xlabel("Epoch (Start Date)")
            plt.ylabel("Orbital Lifetime [years]")
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend()
            plt.tight_layout()

            filename = f"SMA{sma:.0f}km_ECC{ecc}_INC{inc}deg.png".replace(".", "p")
            save_path = os.path.join(output_dir_epoch, filename)
            plt.savefig(save_path, dpi=300)
            plt.close()
            print(f"Saved: {save_path}")

        print("All lifetime vs epoch plots generated successfully.")

    # ----------------------------------------------------------------------
    # 2️⃣ HEATMAPS: MEDIAN LIFETIME VS SMA & ECC (per scenario, per inclination)
    # ----------------------------------------------------------------------
    # if lifetime_heatmap:
    #     print("Generating median lifetime heatmaps...")
    #
    #     if not os.path.isfile(summary_file):
    #         print(f"Summary file not found at {summary_file}")
    #         return
    #     summary = pd.read_csv(summary_file)
    #
    #     scenarios = summary["Scenario"].unique()
    #     inclinations = sorted(summary["Inclination_deg"].unique())
    #
    #     # === Custom colormap ===
    #     colors = [
    #         (0.0, "#2ca02c"),  # green
    #         (0.7, "#ffff00"),  # yellow
    #         (1.0, "#ff0000")   # red
    #     ]
    #     custom_cmap = LinearSegmentedColormap.from_list("lifetime_cmap", colors)
    #     custom_cmap.set_under('black')
    #     custom_cmap.set_over('black')
    #
    #     # === Normalization (clip everything above 5 years) ===
    #     vmin = 2.0
    #     vmax = 5.0
    #     norm = Normalize(vmin=vmin, vmax=vmax, clip=False)
    #
    #     for i, scenario in enumerate(scenarios, start=1):
    #         print(f"[{i}/{len(scenarios)}] Processing scenario: {scenario}")
    #
    #         fig, axes = plt.subplots(
    #             1, len(inclinations),
    #             figsize=(5 * len(inclinations), 5),
    #             constrained_layout=True
    #         )
    #
    #         if len(inclinations) == 1:
    #             axes = [axes]
    #
    #         for ax, inc in zip(axes, inclinations):
    #             subset = summary[
    #                 (summary["Scenario"] == scenario) &
    #                 (summary["Inclination_deg"] == inc)
    #             ]
    #             if subset.empty:
    #                 continue
    #
    #             pivot = subset.pivot_table(
    #                 index="SemiMajorAxis_km",
    #                 columns="Eccentricity",
    #                 values="MedianLifetime_yrs"
    #             ).sort_index(ascending=True)
    #
    #             im = ax.imshow(
    #                 pivot,
    #                 origin="lower",
    #                 cmap=custom_cmap,
    #                 aspect="auto",
    #                 norm=norm
    #             )
    #
    #             ax.set_title(f"Inc = {inc}°")
    #             ax.set_xlabel("Eccentricity")
    #             ax.set_ylabel("Semi-major Axis [km]")
    #
    #             ax.set_xticks(np.arange(len(pivot.columns)))
    #             ax.set_xticklabels([f"{c:.3f}" for c in pivot.columns])
    #             ax.set_yticks(np.arange(len(pivot.index)))
    #             ax.set_yticklabels([f"{r:.0f}" for r in pivot.index])
    #
    #         # === Shared colorbar ===
    #         cbar = fig.colorbar(im, ax=axes, shrink=0.9, extend="both")
    #         cbar.set_label("Median Orbital Lifetime [years]")
    #
    #         fig.suptitle(f"Median Lifetime Heatmap – {scenario.upper()} Model", fontsize=14)
    #
    #         save_path = os.path.join(output_dir_heatmap, f"heatmap_{scenario}.png")
    #         plt.savefig(save_path, dpi=300)
    #         plt.close()
    #         print(f"  → Saved: {save_path}")
    #
    #     print("All heatmaps generated successfully.")


    if lifetime_heatmap:
        print("Generating median lifetime heatmaps...")

        if not os.path.isfile(summary_file):
            print(f"Summary file not found at {summary_file}")
            return
        summary = pd.read_csv(summary_file)

        inclinations = sorted(summary["Inclination_deg"].unique())

        # === Custom colormap ===
        colors = [
            (0.0, "#2ca02c"),  # green
            (0.7, "#ffff00"),  # yellow
            (1.0, "#ff0000")   # red
        ]
        custom_cmap = LinearSegmentedColormap.from_list("lifetime_cmap", colors)
        custom_cmap.set_under('white')
        custom_cmap.set_over('white')

        # === Normalization (clip everything above 5 years) ===
        vmin = 2.0
        vmax = 5.0
        norm = Normalize(vmin=vmin, vmax=vmax, clip=False)

        n_rows = min(4, len(inclinations))
        n_cols = int(np.ceil(len(inclinations) / n_rows))

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5 * n_cols, 4 * n_rows),
            constrained_layout=True
        )

        axes = np.atleast_1d(axes).flatten()

        def conditional_min_max(x, threshold):
            return x.min() if x.mean() < threshold else x.max()

        for ax, inc in zip(axes, inclinations):
            subset = summary[(summary["Inclination_deg"] == inc)]

            if subset.empty:
                ax.axis("off")
                continue

            pivot = subset.pivot_table(
                index="SemiMajorAxis_km",
                columns="Eccentricity",
                values="MedianLifetime_yrs",
                aggfunc=lambda x: conditional_min_max(x, threshold=2.3)
            ).sort_index(ascending=True)

            im = ax.imshow(
                pivot,
                origin="lower",
                cmap=custom_cmap,
                aspect="auto",
                norm=norm
            )

            ax.set_title(f"Inc = {inc}°")
            ax.set_xlabel("Eccentricity")
            ax.set_ylabel("Semi-major Axis [km]")

            ax.set_xticks(np.arange(len(pivot.columns)))
            ax.set_xticklabels([f"{c:.3f}" for c in pivot.columns])
            ax.set_yticks(np.arange(len(pivot.index)))
            ax.set_yticklabels([f"{r:.0f}" for r in pivot.index])

        for ax in axes[len(inclinations):]:
            ax.axis("off")

        # === Shared colorbar ===
        cbar = fig.colorbar(im, ax=axes, shrink=0.9, extend="both")
        cbar.set_label("Median Orbital Lifetime [years]")

        # fig.suptitle(f"Median Lifetime Heatmap", fontsize=14)

        save_path = os.path.join(output_dir_heatmap, f"heatmap.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"  → Saved: {save_path}")

        print("All heatmaps generated successfully.")