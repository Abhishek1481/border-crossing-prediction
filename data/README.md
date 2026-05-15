# Data Directory

## Source

**Bureau of Transportation Statistics (BTS) - Border Crossing Entry Data**

- **URL:** https://www.bts.gov/topics/national-transportation-statistics/border-crossing-entry-data
- **Direct download:** https://data.transportation.gov/api/views/keg4-3bc2/rows.csv?accessType=DOWNLOAD
- **License:** Public domain (US government data)
- **Update frequency:** Monthly
- **Coverage:** January 1996 to present

## How to Obtain the Data

### Option 1: Direct Download
```bash
curl -o data/Border_Crossing_Entry_Data.csv \
  "https://data.transportation.gov/api/views/keg4-3bc2/rows.csv?accessType=DOWNLOAD"
```

### Option 2: BTS Website
1. Navigate to https://www.bts.gov/topics/national-transportation-statistics/border-crossing-entry-data
2. Click the "Download" button
3. Save as `data/Border_Crossing_Entry_Data.csv`

### Option 3: Sample Data Generator
If you don't have internet access, generate realistic synthetic data:
```bash
python generate_sample_data.py
```
This creates `data/Border_Crossing_Entry_Data.csv` with ~150,000 rows matching the BTS schema.

## Schema

| Column | Type | Example | Description |
|--------|------|---------|-------------|
| `Port Name` | string | `San Ysidro` | Name of the border port of entry |
| `State` | string | `California` | US state where port is located |
| `Port Code` | integer | `2506` | BTS numeric port code |
| `Border` | string | `US-Mexico Border` | Which border: US-Mexico or US-Canada |
| `Date` | string | `03 2020` | Month and year of crossing data |
| `Measure` | string | `Pedestrians` | Type of crossing being counted |
| `Value` | integer | `1847293` | Number of crossings recorded |

## Measures

| Measure | Description |
|---------|-------------|
| `Trucks` | Commercial trucks crossing the border |
| `Truck Containers Full` | Truck containers carrying goods |
| `Truck Containers Empty` | Empty truck containers returning |
| `Buses` | Passenger buses |
| `Bus Passengers` | Individual bus passengers |
| `Personal Vehicles` | Private passenger cars |
| `Personal Vehicle Passengers` | Passengers in personal vehicles |
| `Pedestrians` | Individuals crossing on foot |
| `Train Passengers` | Rail passengers |
| `Trains` | Rail cars/trains |

## Key Ports

### US-Mexico Border (Top by volume)
| Port Name | State | Port Code |
|-----------|-------|-----------|
| San Ysidro | California | 2506 |
| El Paso | Texas | 2401 |
| Laredo | Texas | 2304 |
| Hidalgo | Texas | 2309 |
| Otay Mesa | California | 2507 |
| Nogales | Arizona | 2606 |

### US-Canada Border (Top by volume)
| Port Name | State | Port Code |
|-----------|-------|-----------|
| Buffalo-Niagara Falls | New York | 901 |
| Detroit | Michigan | 3801 |
| Blaine | Washington | 3004 |
| Port Huron | Michigan | 3802 |
| Champlain-Rouses Point | New York | 712 |

## File Placement

Place the downloaded CSV at:
```
data/Border_Crossing_Entry_Data.csv
```

The data loaders in `src/data_loader.py` expect this path by default. You can override it with the `--data` CLI argument.

## Data Notes

- Values of `0` are recorded when a port was open but no crossings occurred for that measure
- Some ports opened or closed during the dataset period, resulting in sparse early records
- The COVID-19 pandemic caused dramatic drops beginning in March 2020, especially for pedestrian and bus measures
- The dataset contains approximately 900,000+ rows in the full version (1996-present)
