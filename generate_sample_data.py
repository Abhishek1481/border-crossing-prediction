"""
generate_sample_data.py
-----------------------
Generate realistic synthetic border crossing data matching the BTS schema.

Produces: data/Border_Crossing_Entry_Data.csv

The synthetic data reproduces:
  - Real BTS column names and dtypes
  - Real port names, state assignments, and port codes
  - Realistic monthly crossing volumes with:
      * Long-term growth trends
      * Strong seasonal patterns (summer peaks, December spikes)
      * COVID-19 disruption (March 2020 - December 2021)
      * Post-COVID recovery
      * Mode-specific seasonality profiles
      * Noise/variance consistent with real data

Run:
    python generate_sample_data.py
    python generate_sample_data.py --start 2010 --end 2024 --output data/my_sample.csv
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Port definitions matching real BTS data
# ------------------------------------------------------------------

MEXICO_PORTS = [
    {"Port Name": "San Ysidro",       "State": "California",   "Port Code": "2506"},
    {"Port Name": "El Paso",           "State": "Texas",        "Port Code": "2401"},
    {"Port Name": "Laredo",            "State": "Texas",        "Port Code": "2304"},
    {"Port Name": "Hidalgo",           "State": "Texas",        "Port Code": "2309"},
    {"Port Name": "Otay Mesa",         "State": "California",   "Port Code": "2507"},
    {"Port Name": "Nogales",           "State": "Arizona",      "Port Code": "2606"},
    {"Port Name": "Calexico East",     "State": "California",   "Port Code": "2508"},
    {"Port Name": "Brownsville",       "State": "Texas",        "Port Code": "2301"},
    {"Port Name": "Eagle Pass",        "State": "Texas",        "Port Code": "2303"},
    {"Port Name": "McAllen",           "State": "Texas",        "Port Code": "2310"},
]

CANADA_PORTS = [
    {"Port Name": "Buffalo-Niagara Falls", "State": "New York",     "Port Code": "901"},
    {"Port Name": "Detroit",               "State": "Michigan",     "Port Code": "3801"},
    {"Port Name": "Blaine",                "State": "Washington",   "Port Code": "3004"},
    {"Port Name": "Port Huron",            "State": "Michigan",     "Port Code": "3802"},
    {"Port Name": "Champlain-Rouses Point","State": "New York",     "Port Code": "712"},
    {"Port Name": "Calais",                "State": "Maine",        "Port Code": "101"},
    {"Port Name": "Pembina",               "State": "North Dakota", "Port Code": "3401"},
    {"Port Name": "International Falls",   "State": "Minnesota",    "Port Code": "3601"},
]

MEASURES = [
    "Trucks",
    "Truck Containers Full",
    "Truck Containers Empty",
    "Buses",
    "Bus Passengers",
    "Personal Vehicles",
    "Personal Vehicle Passengers",
    "Pedestrians",
]

# ------------------------------------------------------------------
# Base volumes per port × measure (approximate monthly averages, 2015-level)
# ------------------------------------------------------------------

MEXICO_BASE_VOLUMES = {
    "San Ysidro":   {
        "Trucks": 3_000, "Truck Containers Full": 2_000, "Truck Containers Empty": 800,
        "Buses": 1_200, "Bus Passengers": 38_000,
        "Personal Vehicles": 1_500_000, "Personal Vehicle Passengers": 2_200_000,
        "Pedestrians": 2_000_000,
    },
    "El Paso":      {
        "Trucks": 25_000, "Truck Containers Full": 18_000, "Truck Containers Empty": 7_000,
        "Buses": 3_500, "Bus Passengers": 95_000,
        "Personal Vehicles": 550_000, "Personal Vehicle Passengers": 900_000,
        "Pedestrians": 800_000,
    },
    "Laredo":       {
        "Trucks": 140_000, "Truck Containers Full": 110_000, "Truck Containers Empty": 40_000,
        "Buses": 2_200, "Bus Passengers": 60_000,
        "Personal Vehicles": 400_000, "Personal Vehicle Passengers": 700_000,
        "Pedestrians": 250_000,
    },
    "Hidalgo":      {
        "Trucks": 40_000, "Truck Containers Full": 30_000, "Truck Containers Empty": 12_000,
        "Buses": 2_800, "Bus Passengers": 80_000,
        "Personal Vehicles": 750_000, "Personal Vehicle Passengers": 1_200_000,
        "Pedestrians": 900_000,
    },
    "Otay Mesa":    {
        "Trucks": 35_000, "Truck Containers Full": 28_000, "Truck Containers Empty": 10_000,
        "Buses": 900, "Bus Passengers": 25_000,
        "Personal Vehicles": 320_000, "Personal Vehicle Passengers": 540_000,
        "Pedestrians": 180_000,
    },
    "Nogales":      {
        "Trucks": 18_000, "Truck Containers Full": 14_000, "Truck Containers Empty": 5_000,
        "Buses": 600, "Bus Passengers": 15_000,
        "Personal Vehicles": 200_000, "Personal Vehicle Passengers": 320_000,
        "Pedestrians": 280_000,
    },
    "Calexico East":{
        "Trucks": 22_000, "Truck Containers Full": 16_000, "Truck Containers Empty": 6_500,
        "Buses": 400, "Bus Passengers": 10_000,
        "Personal Vehicles": 280_000, "Personal Vehicle Passengers": 450_000,
        "Pedestrians": 150_000,
    },
    "Brownsville":  {
        "Trucks": 12_000, "Truck Containers Full": 9_000, "Truck Containers Empty": 3_500,
        "Buses": 700, "Bus Passengers": 18_000,
        "Personal Vehicles": 180_000, "Personal Vehicle Passengers": 300_000,
        "Pedestrians": 200_000,
    },
    "Eagle Pass":   {
        "Trucks": 8_000, "Truck Containers Full": 6_000, "Truck Containers Empty": 2_500,
        "Buses": 500, "Bus Passengers": 12_000,
        "Personal Vehicles": 120_000, "Personal Vehicle Passengers": 200_000,
        "Pedestrians": 130_000,
    },
    "McAllen":      {
        "Trucks": 6_000, "Truck Containers Full": 4_500, "Truck Containers Empty": 1_800,
        "Buses": 300, "Bus Passengers": 8_000,
        "Personal Vehicles": 90_000, "Personal Vehicle Passengers": 150_000,
        "Pedestrians": 80_000,
    },
}

CANADA_BASE_VOLUMES = {
    "Buffalo-Niagara Falls": {
        "Trucks": 40_000, "Truck Containers Full": 30_000, "Truck Containers Empty": 12_000,
        "Buses": 2_500, "Bus Passengers": 70_000,
        "Personal Vehicles": 500_000, "Personal Vehicle Passengers": 900_000,
        "Pedestrians": 80_000,
    },
    "Detroit": {
        "Trucks": 80_000, "Truck Containers Full": 60_000, "Truck Containers Empty": 22_000,
        "Buses": 1_800, "Bus Passengers": 50_000,
        "Personal Vehicles": 600_000, "Personal Vehicle Passengers": 1_100_000,
        "Pedestrians": 40_000,
    },
    "Blaine": {
        "Trucks": 20_000, "Truck Containers Full": 15_000, "Truck Containers Empty": 6_000,
        "Buses": 1_200, "Bus Passengers": 35_000,
        "Personal Vehicles": 380_000, "Personal Vehicle Passengers": 680_000,
        "Pedestrians": 35_000,
    },
    "Port Huron": {
        "Trucks": 30_000, "Truck Containers Full": 23_000, "Truck Containers Empty": 9_000,
        "Buses": 900, "Bus Passengers": 25_000,
        "Personal Vehicles": 280_000, "Personal Vehicle Passengers": 500_000,
        "Pedestrians": 15_000,
    },
    "Champlain-Rouses Point": {
        "Trucks": 14_000, "Truck Containers Full": 10_000, "Truck Containers Empty": 4_000,
        "Buses": 600, "Bus Passengers": 15_000,
        "Personal Vehicles": 160_000, "Personal Vehicle Passengers": 290_000,
        "Pedestrians": 8_000,
    },
    "Calais": {
        "Trucks": 8_000, "Truck Containers Full": 6_000, "Truck Containers Empty": 2_500,
        "Buses": 300, "Bus Passengers": 8_000,
        "Personal Vehicles": 90_000, "Personal Vehicle Passengers": 160_000,
        "Pedestrians": 5_000,
    },
    "Pembina": {
        "Trucks": 6_000, "Truck Containers Full": 4_500, "Truck Containers Empty": 1_800,
        "Buses": 200, "Bus Passengers": 5_000,
        "Personal Vehicles": 60_000, "Personal Vehicle Passengers": 110_000,
        "Pedestrians": 2_000,
    },
    "International Falls": {
        "Trucks": 5_000, "Truck Containers Full": 4_000, "Truck Containers Empty": 1_500,
        "Buses": 150, "Bus Passengers": 4_000,
        "Personal Vehicles": 45_000, "Personal Vehicle Passengers": 80_000,
        "Pedestrians": 1_500,
    },
}

# ------------------------------------------------------------------
# Seasonal profiles: multiplicative index by month (Jan=1)
# ------------------------------------------------------------------

SEASONAL_PROFILES = {
    "Pedestrians": {  # Mexico border: peaks July + December
        "Mexico": np.array([0.85, 0.80, 0.92, 0.95, 1.00, 1.05, 1.25, 1.22, 1.00, 0.95, 0.90, 1.15]),
        "Canada": np.array([0.80, 0.78, 0.90, 1.00, 1.10, 1.15, 1.30, 1.28, 1.05, 0.90, 0.82, 0.92]),
    },
    "Personal Vehicles": {
        "Mexico": np.array([0.88, 0.82, 0.95, 0.98, 1.02, 1.05, 1.18, 1.15, 1.00, 0.98, 0.90, 1.09]),
        "Canada": np.array([0.75, 0.72, 0.88, 1.00, 1.12, 1.20, 1.35, 1.32, 1.10, 0.90, 0.78, 0.88]),
    },
    "Personal Vehicle Passengers": {
        "Mexico": np.array([0.88, 0.82, 0.95, 0.98, 1.02, 1.05, 1.18, 1.15, 1.00, 0.98, 0.90, 1.09]),
        "Canada": np.array([0.75, 0.72, 0.88, 1.00, 1.12, 1.20, 1.35, 1.32, 1.10, 0.90, 0.78, 0.88]),
    },
    "Buses": {
        "Mexico": np.array([0.82, 0.78, 0.90, 0.95, 1.02, 1.05, 1.20, 1.18, 1.02, 0.98, 0.88, 1.12]),
        "Canada": np.array([0.72, 0.68, 0.85, 0.98, 1.10, 1.18, 1.32, 1.30, 1.08, 0.88, 0.74, 0.87]),
    },
    "Bus Passengers": {
        "Mexico": np.array([0.82, 0.78, 0.90, 0.95, 1.02, 1.05, 1.20, 1.18, 1.02, 0.98, 0.88, 1.12]),
        "Canada": np.array([0.72, 0.68, 0.85, 0.98, 1.10, 1.18, 1.32, 1.30, 1.08, 0.88, 0.74, 0.87]),
    },
    "Trucks": {  # Freight is more uniform; slight dip in Feb/summer
        "Mexico": np.array([1.02, 0.90, 1.05, 1.05, 1.02, 0.98, 0.96, 0.97, 1.02, 1.05, 1.00, 0.98]),
        "Canada": np.array([0.95, 0.88, 0.98, 1.05, 1.08, 1.05, 1.02, 1.02, 1.05, 1.08, 1.00, 0.84]),
    },
    "Truck Containers Full": {
        "Mexico": np.array([1.02, 0.90, 1.05, 1.05, 1.02, 0.98, 0.96, 0.97, 1.02, 1.05, 1.00, 0.98]),
        "Canada": np.array([0.95, 0.88, 0.98, 1.05, 1.08, 1.05, 1.02, 1.02, 1.05, 1.08, 1.00, 0.84]),
    },
    "Truck Containers Empty": {
        "Mexico": np.array([1.00, 0.92, 1.03, 1.04, 1.01, 0.99, 0.97, 0.98, 1.01, 1.04, 1.00, 0.99]),
        "Canada": np.array([0.96, 0.90, 0.99, 1.04, 1.06, 1.04, 1.01, 1.01, 1.04, 1.06, 1.00, 0.87]),
    },
}

# ------------------------------------------------------------------
# COVID impact factors (multiplicative, applied Mar 2020 - Dec 2021)
# ------------------------------------------------------------------

COVID_IMPACT = {
    # (year, month) -> {measure -> factor}
    # Severe drop April 2020, gradual recovery
}


def _covid_factor(year: int, month: int, measure: str, border: str) -> float:
    """Return a multiplicative COVID factor for a given year/month/measure."""
    if year < 2020 or year > 2021:
        return 1.0
    if year == 2020 and month < 3:
        return 1.0

    # Months since March 2020 (0-indexed)
    months_in = (year - 2020) * 12 + (month - 3)

    # Passenger modes hit harder than freight
    if measure in ("Pedestrians", "Bus Passengers"):
        drop = 0.75  # initial drop: -75%
        recovery_rate = 0.04  # ~4% per month recovery
    elif measure in ("Buses", "Personal Vehicles", "Personal Vehicle Passengers"):
        drop = 0.55
        recovery_rate = 0.04
    elif measure in ("Trucks", "Truck Containers Full", "Truck Containers Empty"):
        drop = 0.20  # freight less impacted
        recovery_rate = 0.06
    else:
        drop = 0.40
        recovery_rate = 0.04

    # Severity ramp: worst in Apr-May 2020
    if months_in == 0:  # March 2020
        severity = 0.5
    elif months_in == 1:  # April 2020 - worst
        severity = 1.0
    elif months_in == 2:  # May 2020
        severity = 0.9
    else:
        severity = 1.0

    # Recovery over time
    recovered = min(months_in * recovery_rate, 1.0)
    factor = 1.0 - drop * severity * (1.0 - recovered)
    return max(factor, 0.05)  # never go below 5% of normal


# ------------------------------------------------------------------
# Main generator
# ------------------------------------------------------------------

def generate_sample_data(
    start_year: int = 2010,
    end_year: int = 2024,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic BTS border crossing dataset.

    Parameters
    ----------
    start_year, end_year : int
    random_seed : int

    Returns
    -------
    pd.DataFrame matching BTS schema
    """
    rng = np.random.default_rng(random_seed)
    rows = []

    # Date range
    dates = pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{end_year}-12-01",
        freq="MS",
    )

    # Annual growth trends (rough, by border type)
    def trend_factor(year: int, border_type: str, measure: str) -> float:
        """Year-level growth multiplier relative to 2015."""
        base_year = 2015
        if border_type == "Mexico":
            if measure in ("Pedestrians", "Personal Vehicles", "Personal Vehicle Passengers"):
                annual_growth = 0.02  # 2% / year
            else:
                annual_growth = 0.03
        else:
            annual_growth = 0.015

        years_offset = year - base_year
        # Slow growth pre-2000, faster 2000-2019, partial recovery 2022+
        return (1 + annual_growth) ** years_offset

    for date in dates:
        year = date.year
        month = date.month
        date_str = date.strftime("%-m %Y") if hasattr(date, "strftime") else f"{date.month} {date.year}"
        # Windows-safe date format
        date_str = f"{date.month} {date.year}"

        for border_type, port_list, base_volumes in [
            ("Mexico", MEXICO_PORTS, MEXICO_BASE_VOLUMES),
            ("Canada", CANADA_PORTS, CANADA_BASE_VOLUMES),
        ]:
            border_label = f"US-{border_type} Border"

            for port_info in port_list:
                port_name = port_info["Port Name"]
                if port_name not in base_volumes:
                    continue

                port_volumes = base_volumes[port_name]

                for measure in MEASURES:
                    base_val = port_volumes.get(measure, 0)
                    if base_val == 0:
                        continue

                    # Seasonal adjustment
                    seasonal_key = border_type
                    profile = SEASONAL_PROFILES.get(measure, {})
                    seasonal_mult = profile.get(seasonal_key, np.ones(12))[month - 1]

                    # Trend
                    t_factor = trend_factor(year, border_type, measure)

                    # COVID impact
                    covid_mult = _covid_factor(year, month, measure, border_type)

                    # Compute mean volume
                    mean_val = base_val * seasonal_mult * t_factor * covid_mult

                    # Add noise (log-normal noise, ~10% CV)
                    noise = rng.lognormal(mean=0, sigma=0.08)
                    value = int(max(0, round(mean_val * noise)))

                    rows.append({
                        "Port Name": port_name,
                        "State": port_info["State"],
                        "Port Code": port_info["Port Code"],
                        "Border": border_label,
                        "Date": date_str,
                        "Measure": measure,
                        "Value": value,
                    })

    df = pd.DataFrame(rows)
    logger.info(
        "Generated %d rows: %d ports, %d measures, %d months (%d-%d)",
        len(df),
        df["Port Name"].nunique(),
        df["Measure"].nunique(),
        df["Date"].nunique(),
        start_year,
        end_year,
    )
    return df


def save_sample_data(
    df: pd.DataFrame,
    output_path: str | Path = "data/Border_Crossing_Entry_Data.csv",
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Sample data saved to %s (%d rows, %.1f MB)",
                output_path, len(df), output_path.stat().st_size / 1e6)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic BTS border crossing data")
    parser.add_argument("--start", type=int, default=2010, help="Start year (default: 2010)")
    parser.add_argument("--end", type=int, default=2024, help="End year (default: 2024)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output",
        default="data/Border_Crossing_Entry_Data.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    logger.info("Generating sample data from %d to %d ...", args.start, args.end)
    df = generate_sample_data(
        start_year=args.start,
        end_year=args.end,
        random_seed=args.seed,
    )
    save_sample_data(df, args.output)

    # Print a quick preview
    print("\n=== Sample Data Preview ===")
    print(df.head(10).to_string(index=False))
    print(f"\nTotal rows: {len(df):,}")
    print(f"Date range: {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")
    print(f"Borders: {df['Border'].unique().tolist()}")
    print(f"Measures: {sorted(df['Measure'].unique())}")
    print(f"Ports: {df['Port Name'].nunique()}")


if __name__ == "__main__":
    main()
