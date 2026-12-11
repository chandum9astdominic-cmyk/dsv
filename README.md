# SDG 10 — Reduced Inequalities | DSV Lab Project

This project applies the techniques from **Data Science and Visualization Laboratory Experiments 1–11** to one dataset: the OECD/UN Sustainable Development Goal 10 (Reduced Inequalities) CSV.

## Project objective

Explore how SDG 10 indicators vary across reporting countries and years, inspect demographic disaggregations where available, and communicate patterns using statistical summaries, static charts and interactive maps.

## Dataset

Place the supplied CSV at `data/sdg10.csv`. The dataset has 26,337 rows and 40 columns in the supplied copy. Important fields include:

- `REF_AREA`, `Reference area` — reporting country/area
- `SDG_INDICATOR`, `SDG indicator` — SDG indicator
- `SDG_SERIES`, `SDG series` — detailed measure/series
- `TIME_PERIOD` — observation year
- `OBS_VALUE` — numeric observation
- `SEX`, `AGE`, `INCOME_WEALTH_QUANTILE`, `EDUCATION_LEV`, `DEG_URB` — disaggregation dimensions
- `UNIT_MEASURE`, `Unit of measure` — measurement unit

The CSV is not a water-quality dataset. The water-potability and India-affected-water projects are used only as references for coding workflow and visualization style; this project analyzes SDG 10.

## Experiments mapped to the SDG 10 dataset

| Lab experiment | Technique from lab | SDG 10 adaptation |
|---|---|---|
| 1 | Statistical analysis | Mean, median, mode, variance, standard deviation and range of `OBS_VALUE` by SDG series |
| 2 | Cleaning and exploration | Missing values, duplicates, text cleanup, year conversion and demographic dimension inspection |
| 3 | EDA and statistical analysis | Record counts by country, indicator and year; grouped summaries |
| 4 | Trend visualization | Yearly line chart for one selected SDG series; highest/lowest annual mean |
| 5 | Subplots and GridSpec | Four-panel dashboard: value histogram, country comparison, yearly trend and record counts |
| 6 | Scatter, bubble and correlation | Year vs value scatter; bubble size for country coverage; correlation heatmap of yearly summaries |
| 7 | Boxplot and violin plot | Compare observation distributions across available demographic groups (such as age) within a selected SDG series |
| 8 | Heatmap, pairplot and KDE | Correlations and pairwise patterns across overlapping SDG series; KDE for one series |
| 9 | Barplot and boxplot | Country comparison for the latest year of a selected series; distribution across series |
| 10 | Folium and GeoJSON | Country choropleth for the selected series and latest year |
| 11 | Geospatial visualization | Interactive country markers with popups showing selected-series values |

## Important interpretation rules

1. **Do not compare raw values from different SDG series unless their definitions and units are compatible.** A percentage, currency amount, ratio and count are not interchangeable.
2. The script chooses the most frequently reported `SDG_SERIES` as its default focus. You can override it with `--series`.
3. A larger observation value is not automatically better. Interpret direction using the indicator definition.
4. Country maps depend on matching the dataset's `REF_AREA` codes to ISO-3 codes in the GeoJSON file. The map code reports if matching is incomplete.
5. Experiments 10 and 11 require internet access on the first run to download country boundaries. You can alternatively place a compatible `countries.geojson` file in `data/`.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Copy the CSV to `data/sdg10.csv`, then run:

```bash
python sdg10_analysis.py
```

Focus on a particular SDG series:

```bash
python sdg10_analysis.py --series 10_4_1_SG_INEQ_INC
```

Skip maps:

```bash
python sdg10_analysis.py --no-maps
```

## Outputs

The script creates:

- `outputs/sdg10_cleaned.csv`
- CSV statistical summaries and country/indicator/year tables
- `outputs/figures/` — line chart, GridSpec dashboard, scatter, bubble, heatmaps, pairplot, KDE, boxplots, violin plot and barplot
- `outputs/maps/` — interactive Folium HTML maps, when GeoJSON is available
- `outputs/interpretation_summary.txt`

## Notes

The project is written as one reproducible Python script so it can be run from VS Code, Jupyter-compatible terminals or a command prompt. The raw dataset is not committed in this repository; add your local copy as `data/sdg10.csv`.