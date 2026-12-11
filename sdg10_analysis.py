"""
SDG 10: Reduced Inequalities — Data Science & Visualization Lab Project
Applies the techniques from DSV Laboratory Experiments 1–11 to the supplied
OECD/UN SDG 10 CSV. All outputs are written to the outputs/ directory.

Run:
    pip install -r requirements.txt
    python sdg10_analysis.py --input data/sdg10.csv

Optional:
    python sdg10_analysis.py --input data/sdg10.csv --series 10_4_1_SG_INEQ_INC
    python sdg10_analysis.py --input data/sdg10.csv --no-maps

Important:
The dataset contains multiple SDG indicators, units and disaggregation groups.
Do not compare raw values across different indicators/units as if they were
the same measure. Cross-country and time comparisons are made within a
single SDG series wherever appropriate.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
MAPS = OUTPUT / "maps"
GEOJSON_PATH = ROOT / "data" / "countries.geojson"

NUMERIC = ["TIME_PERIOD", "OBS_VALUE"]
DIMENSION_COLUMNS = [
    "REF_AREA", "Reference area", "SDG_INDICATOR", "SDG indicator",
    "SDG_SERIES", "SDG series", "AGE", "Age", "SEX", "Sex",
    "INCOME_WEALTH_QUANTILE", "Income or wealth quantile",
    "EDUCATION_LEV", "Education level", "DEG_URB",
    "Degree of urbanisation", "UNIT_MEASURE", "Unit of measure",
]


def ensure_dirs():
    for folder in (OUTPUT, FIGURES, MAPS, ROOT / "data"):
        folder.mkdir(parents=True, exist_ok=True)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = {
        "REF_AREA", "Reference area", "SDG_INDICATOR", "SDG indicator",
        "SDG_SERIES", "SDG series", "TIME_PERIOD", "OBS_VALUE",
        "UNIT_MEASURE", "Unit of measure",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    # Normalize strings and numeric fields without changing source labels.
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("string").str.strip()
    df["TIME_PERIOD"] = pd.to_numeric(df["TIME_PERIOD"], errors="coerce")
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    return df


def save_table(frame: pd.DataFrame, name: str):
    frame.to_csv(OUTPUT / name, index=True)


def choose_series(df: pd.DataFrame, requested: str | None) -> str:
    counts = df.dropna(subset=["OBS_VALUE"]).groupby("SDG_SERIES").size()
    if requested:
        if requested not in counts.index:
            raise ValueError(
                f"Series '{requested}' not found. Available series include: "
                + ", ".join(counts.sort_values(ascending=False).head(12).index)
            )
        return requested
    return str(counts.idxmax())


def series_frame(df: pd.DataFrame, series: str) -> pd.DataFrame:
    data = df.loc[df["SDG_SERIES"].eq(series)].copy()
    data = data.dropna(subset=["TIME_PERIOD", "OBS_VALUE", "REF_AREA"])
    # Prefer total/national-level observations where available.
    for dimension in ["AGE", "SEX", "INCOME_WEALTH_QUANTILE", "EDUCATION_LEV", "DEG_URB"]:
        if dimension in data and data[dimension].eq("_T").any():
            data = data.loc[data[dimension].eq("_T")].copy()
    return data


def exp1_statistical_analysis(df: pd.DataFrame):
    print("\\nEXPERIMENT 1 — STATISTICAL ANALYSIS")
    values = df.groupby(["SDG_SERIES", "SDG series"])["OBS_VALUE"]
    stats = values.agg(
        count="count", mean="mean", median="median", variance="var",
        standard_deviation="std", minimum="min", maximum="max"
    )
    modes = values.agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
    stats["mode"] = modes
    stats["range"] = stats["maximum"] - stats["minimum"]
    stats.to_csv(OUTPUT / "exp01_statistical_summary.csv")
    print(stats.head(12).round(3).to_string())
    print("Saved exp01_statistical_summary.csv")


def exp2_cleaning_exploration(raw: pd.DataFrame):
    print("\\nEXPERIMENT 2 — CLEANING AND EXPLORATION")
    print("Original shape:", raw.shape)
    print("Missing values before cleaning:")
    print(raw.isna().sum().to_string())
    duplicate_count = int(raw.duplicated().sum())
    print("Duplicate rows:", duplicate_count)

    clean = raw.copy()
    text_cols = clean.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        clean[col] = clean[col].astype("string").str.strip()
    clean = clean.drop_duplicates().copy()
    clean = clean.dropna(subset=["REF_AREA", "SDG_SERIES", "TIME_PERIOD", "OBS_VALUE"])
    clean["TIME_PERIOD"] = clean["TIME_PERIOD"].astype(int)

    clean.to_csv(OUTPUT / "sdg10_cleaned.csv", index=False)
    clean.isna().sum().to_csv(OUTPUT / "exp02_missing_values_after_cleaning.csv")
    print("Shape after cleaning:", clean.shape)
    print("Rows removed as duplicates:", duplicate_count)
    print("Saved cleaned data and missing-value report.")
    print("\\nAvailable disaggregation categories:")
    for code, label in [
        ("SEX", "Sex"), ("AGE", "Age"), ("INCOME_WEALTH_QUANTILE", "Income/wealth"),
        ("EDUCATION_LEV", "Education"), ("DEG_URB", "Urbanisation")
    ]:
        if code in clean:
            print(f"{label}: {clean[code].nunique(dropna=True)} categories")
    return clean


def exp3_eda(df: pd.DataFrame):
    print("\\nEXPERIMENT 3 — EDA AND STATISTICAL ANALYSIS")
    country_counts = df.groupby(["REF_AREA", "Reference area"]).size().sort_values(ascending=False)
    indicator_counts = df.groupby(["SDG_INDICATOR", "SDG indicator"]).size().sort_values(ascending=False)
    year_counts = df.groupby("TIME_PERIOD").size().sort_index()
    country_counts.to_csv(OUTPUT / "exp03_records_by_country.csv")
    indicator_counts.to_csv(OUTPUT / "exp03_records_by_indicator.csv")
    year_counts.to_csv(OUTPUT / "exp03_records_by_year.csv")
    print("Top countries by number of records:")
    print(country_counts.head(10).to_string())
    print("\\nRecords by SDG indicator:")
    print(indicator_counts.to_string())
    print("\\nObservation period:", int(df.TIME_PERIOD.min()), "to", int(df.TIME_PERIOD.max()))


def exp4_trend_visualization(df: pd.DataFrame, series: str):
    print("\\nEXPERIMENT 4 — TREND VISUALIZATION")
    data = series_frame(df, series)
    # Aggregate only within the selected series, preserving unit consistency.
    yearly = data.groupby("TIME_PERIOD")["OBS_VALUE"].mean().sort_index()
    yearly.to_csv(OUTPUT / "exp04_yearly_average_selected_series.csv")
    if yearly.empty:
        print("No usable observations for trend analysis.")
        return
    plt.figure(figsize=(12, 5))
    plt.plot(yearly.index, yearly.values, marker="o", linewidth=1.8)
    plt.title(f"SDG 10 Trend Over Time — {series}")
    plt.xlabel("Year")
    plt.ylabel("Mean observation value (within selected series)")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp04_time_series_trend.png", dpi=160)
    plt.close()
    high_year, low_year = yearly.idxmax(), yearly.idxmin()
    print("Selected series:", series)
    print(f"Highest annual mean: {yearly.loc[high_year]:.4g} in {high_year}")
    print(f"Lowest annual mean: {yearly.loc[low_year]:.4g} in {low_year}")
    print("Saved exp04_time_series_trend.png")


def exp5_gridspec_dashboard(df: pd.DataFrame, series: str):
    print("\\nEXPERIMENT 5 — SUBPLOTS AND GRIDSPEC DASHBOARD")
    data = series_frame(df, series)
    if data.empty:
        return
    country = data.groupby("Reference area")["OBS_VALUE"].mean().sort_values(ascending=False)
    year = data.groupby("TIME_PERIOD")["OBS_VALUE"].mean().sort_index()
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(data["OBS_VALUE"], bins=20)
    ax1.set_title("Distribution of observation values")
    ax1.set_xlabel("Observation value")
    ax1.set_ylabel("Frequency")
    ax2 = fig.add_subplot(gs[0, 1])
    country.tail(10).sort_values().plot(kind="barh", ax=ax2)
    ax2.set_title("10 countries with lowest mean values")
    ax2.set_xlabel("Mean observation value")
    ax3 = fig.add_subplot(gs[1, 0])
    year.plot(kind="line", marker="o", ax=ax3)
    ax3.set_title("Mean value by year")
    ax3.set_xlabel("Year")
    ax4 = fig.add_subplot(gs[1, 1])
    data["Reference area"].value_counts().head(10).plot(kind="bar", ax=ax4)
    ax4.set_title("Top 10 countries by observation count")
    ax4.set_ylabel("Records")
    ax4.tick_params(axis="x", rotation=45)
    fig.suptitle(f"SDG 10 Analysis Dashboard — {series}")
    fig.tight_layout()
    fig.savefig(FIGURES / "exp05_gridspec_dashboard.png", dpi=160)
    plt.close(fig)
    print("Saved exp05_gridspec_dashboard.png")


def exp6_scatter_bubble_correlation(df: pd.DataFrame, series: str):
    print("\\nEXPERIMENT 6 — SCATTER, BUBBLE AND CORRELATION")
    data = series_frame(df, series)
    yearly = data.groupby("TIME_PERIOD").agg(
        mean_value=("OBS_VALUE", "mean"),
        median_value=("OBS_VALUE", "median"),
        country_count=("REF_AREA", "nunique"),
        record_count=("OBS_VALUE", "size"),
    ).reset_index()
    if len(yearly) < 2:
        print("Not enough yearly observations for correlation analysis.")
        return
    plt.figure(figsize=(8, 5))
    plt.scatter(yearly["TIME_PERIOD"], yearly["mean_value"], alpha=0.8)
    plt.title(f"Year vs Mean SDG 10 Value — {series}")
    plt.xlabel("Year")
    plt.ylabel("Mean observation value")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp06_scatter_year_value.png", dpi=160)
    plt.close()

    sizes = 30 + 20 * yearly["country_count"]
    plt.figure(figsize=(8, 5))
    plt.scatter(yearly["TIME_PERIOD"], yearly["mean_value"], s=sizes, alpha=0.55)
    plt.title(f"Bubble Plot: Year, Mean Value and Country Coverage — {series}")
    plt.xlabel("Year")
    plt.ylabel("Mean observation value")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp06_bubble_year_value_coverage.png", dpi=160)
    plt.close()

    corr = yearly[["TIME_PERIOD", "mean_value", "median_value", "country_count", "record_count"]].corr()
    corr.to_csv(OUTPUT / "exp06_correlation_matrix.csv")
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix — Selected SDG 10 Series")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp06_correlation_heatmap.png", dpi=160)
    plt.close()
    print(corr.round(3).to_string())
    print("Saved scatter, bubble and correlation plots.")


def exp7_box_violin(df: pd.DataFrame, series: str):
    print("\\nEXPERIMENT 7 — BOXPLOT AND VIOLIN PLOT")
    data = df[df["SDG_SERIES"].eq(series)].dropna(subset=["OBS_VALUE"]).copy()
    dimension = next(
        (c for c in ["AGE", "SEX", "INCOME_WEALTH_QUANTILE", "EDUCATION_LEV", "DEG_URB"]
         if c in data and data[c].nunique() > 1),
        None
    )
    if dimension:
        data = data[data[dimension].ne("_T")].copy()
        labels = {
            "AGE": "Age", "SEX": "Sex", "INCOME_WEALTH_QUANTILE": "Income/wealth",
            "EDUCATION_LEV": "Education", "DEG_URB": "Urbanisation"
        }
        x_label = labels[dimension]
        data["Group"] = data[dimension].astype(str)
    else:
        counts = df.groupby("SDG_SERIES").size().sort_values(ascending=False)
        data = df[df["SDG_SERIES"].isin(counts.head(6).index)].copy()
        data["Group"] = data["SDG_SERIES"].astype(str)
        x_label = "SDG series (units may differ)"
    if data["Group"].nunique() < 2:
        print("No suitable categorical breakdown for boxplot/violin plot.")
        return
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=data, x="Group", y="OBS_VALUE")
    plt.xticks(rotation=35, ha="right")
    plt.title(f"Observation Values by {x_label} — {series}")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp07_boxplot_by_group.png", dpi=160)
    plt.close()
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=data, x="Group", y="OBS_VALUE", cut=0)
    plt.xticks(rotation=35, ha="right")
    plt.title(f"Observation Value Distribution by {x_label} — {series}")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp07_violin_by_group.png", dpi=160)
    plt.close()
    print(f"Grouped by {x_label}. Saved boxplot and violin plot.")


def exp8_heatmap_pairplot_kde(df: pd.DataFrame):
    print("\\nEXPERIMENT 8 — HEATMAP, PAIRPLOT AND KDE")
    # Pivot series into columns so each row is a country-year combination.
    subset = df.dropna(subset=["OBS_VALUE", "TIME_PERIOD"])
    pivot = subset.pivot_table(
        index=["REF_AREA", "TIME_PERIOD"], columns="SDG_SERIES",
        values="OBS_VALUE", aggfunc="mean"
    )
    numeric = pivot.select_dtypes(include=np.number)
    useful = numeric.loc[:, numeric.notna().sum() >= 8]
    if useful.shape[1] >= 2:
        # Select up to 8 series with the most complete observations.
        cols = useful.notna().sum().sort_values(ascending=False).head(8).index
        selected = useful[cols]
        corr = selected.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap Across SDG 10 Series")
        plt.tight_layout()
        plt.savefig(FIGURES / "exp08_series_heatmap.png", dpi=160)
        plt.close()

        pair_data = selected.dropna()
        if len(pair_data) > 1500:
            pair_data = pair_data.sample(1500, random_state=42)
        if len(pair_data) >= 3:
            sns.pairplot(
                pair_data, corner=True, diag_kind="hist",
                plot_kws={"color": "steelblue", "alpha": 0.55},
                diag_kws={"color": "steelblue"}
            )
            plt.savefig(FIGURES / "exp08_pairplot.png", dpi=160)
            plt.close()
    else:
        print("Not enough overlapping series observations for a pairplot/series correlation heatmap.")

    # KDE on a single most common series to avoid mixing incompatible units.
    common_series = subset["SDG_SERIES"].value_counts().index[0]
    values = subset.loc[subset["SDG_SERIES"].eq(common_series), "OBS_VALUE"].dropna()
    if len(values) > 1 and values.nunique() > 1:
        plt.figure(figsize=(9, 5))
        sns.kdeplot(x=values, fill=True)
        plt.title(f"KDE Distribution — {common_series}")
        plt.xlabel("Observation value")
        plt.tight_layout()
        plt.savefig(FIGURES / "exp08_kde_selected_series.png", dpi=160)
        plt.close()
    print("Saved heatmap/pairplot/KDE outputs where overlapping data permits.")


def exp9_bar_box(df: pd.DataFrame, series: str):
    print("\\nEXPERIMENT 9 — BARPLOT AND BOXPLOT")
    data = series_frame(df, series)
    latest_year = int(data["TIME_PERIOD"].max())
    latest = data[data["TIME_PERIOD"].eq(latest_year)]
    country_means = latest.groupby("Reference area")["OBS_VALUE"].mean().sort_values(ascending=False)
    top = country_means.head(12).sort_values()
    plt.figure(figsize=(11, 7))
    sns.barplot(x=top.values, y=top.index, color="steelblue")
    plt.title(f"Countries with Highest Values — {series} ({latest_year})")
    plt.xlabel("Observation value")
    plt.ylabel("Country")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp09_country_barplot.png", dpi=160)
    plt.close()

    selected = df[df["SDG_SERIES"].isin(df["SDG_SERIES"].value_counts().head(8).index)].copy()
    plt.figure(figsize=(13, 6))
    sns.boxplot(data=selected, x="SDG_SERIES", y="OBS_VALUE")
    plt.xticks(rotation=35, ha="right")
    plt.title("Distribution Across Frequently Reported SDG 10 Series")
    plt.tight_layout()
    plt.savefig(FIGURES / "exp09_series_boxplot.png", dpi=160)
    plt.close()
    country_means.to_csv(OUTPUT / "exp09_latest_year_country_comparison.csv")
    print("Latest year:", latest_year)
    print("Top countries:")
    print(country_means.head(10).to_string())
    print("Saved barplot and boxplot.")


def download_geojson():
    if GEOJSON_PATH.exists():
        return GEOJSON_PATH
    import urllib.request
    url = (
        "https://raw.githubusercontent.com/datasets/geo-countries/master/"
        "data/countries.geojson"
    )
    print("Downloading country GeoJSON boundaries...")
    urllib.request.urlretrieve(url, GEOJSON_PATH)
    return GEOJSON_PATH


def country_key(feature):
    props = feature.get("properties", {})
    for key in ("ISO3166-1-Alpha-3", "ISO_A3", "ADM0_A3", "iso_a3", "ISO_A3_EH"):
        value = props.get(key)
        if value and value not in ("-99", "None"):
            return str(value).upper()
    return None


def exp10_choropleth(df: pd.DataFrame, series: str):
    print("\\nEXPERIMENT 10 — FOLIUM AND GEOJSON CHOROPLETH")
    try:
        import folium
    except ImportError:
        print("Folium is not installed; install requirements.txt to create maps.")
        return
    try:
        geo_path = download_geojson()
        geo = json.loads(geo_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print("Could not obtain country GeoJSON:", exc)
        print("Place a country-boundaries file at data/countries.geojson and rerun.")
        return

    data = series_frame(df, series)
    latest_year = int(data["TIME_PERIOD"].max())
    latest = data[data["TIME_PERIOD"].eq(latest_year)]
    country_values = latest.groupby("REF_AREA")["OBS_VALUE"].mean().to_dict()
    features = []
    for feature in geo.get("features", []):
        code = country_key(feature)
        if code in country_values:
            feature.setdefault("properties", {})["sdg_value"] = float(country_values[code])
            features.append(feature)
    if not features:
        print("No REF_AREA codes matched the GeoJSON ISO3 country codes.")
        print("Map not generated; inspect REF_AREA codes and GeoJSON properties.")
        return
    for feature in features:
        props = feature.setdefault("properties", {})
        props["display_country"] = (
            props.get("ADMIN") or props.get("name") or props.get("NAME")
            or props.get("formal_en") or props.get("ISO3166-1-Alpha-3")
        )
    geo_matched = {"type": "FeatureCollection", "features": features}
    map_obj = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB positron")
    folium.Choropleth(
        geo_data=geo_matched,
        data=pd.DataFrame({"REF_AREA": list(country_values), "value": list(country_values.values())}),
        columns=["REF_AREA", "value"],
        key_on="feature.id" if False else "feature.properties.ISO3166-1-Alpha-3",
        fill_color="YlOrRd",
        fill_opacity=0.75,
        line_opacity=0.25,
        legend_name=f"SDG 10 observation value ({series}, {latest_year})",
        nan_fill_color="lightgray",
    ).add_to(map_obj)
    folium.GeoJson(
        geo_matched,
        tooltip=folium.GeoJsonTooltip(
            fields=["display_country", "sdg_value"],
            aliases=["Country:", "Observation value:"],
            localize=True,
            sticky=False,
        ),
        name="Country details",
    ).add_to(map_obj)
    folium.LayerControl().add_to(map_obj)
    map_obj.save(MAPS / "exp10_sdg10_choropleth.html")
    print(f"Saved choropleth for {len(features)} matched countries ({latest_year}).")


def exp11_country_marker_map(df: pd.DataFrame, series: str):
    print("\\nEXPERIMENT 11 — GEOSPATIAL MARKER VISUALIZATION")
    try:
        import folium
    except ImportError:
        print("Folium is not installed; install requirements.txt to create maps.")
        return
    try:
        geo_path = download_geojson()
        geo = json.loads(geo_path.read_text(encoding="utf-8"))
        from shapely.geometry import shape
    except Exception as exc:
        print("Could not prepare country centroids:", exc)
        return
    data = series_frame(df, series)
    latest_year = int(data["TIME_PERIOD"].max())
    latest = data[data["TIME_PERIOD"].eq(latest_year)]
    country_values = latest.groupby("REF_AREA").agg(
        country=("Reference area", "first"),
        value=("OBS_VALUE", "mean"),
        records=("OBS_VALUE", "size"),
    )
    m = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB positron")
    marker_count = 0
    for feature in geo.get("features", []):
        code = country_key(feature)
        if code not in country_values.index:
            continue
        try:
            centroid = shape(feature["geometry"]).representative_point()
            row = country_values.loc[code]
            popup = (
                f"<b>{row['country']}</b><br>"
                f"Series: {series}<br>Year: {latest_year}<br>"
                f"Mean value: {row['value']:.4g}<br>"
                f"Records: {int(row['records'])}"
            )
            folium.CircleMarker(
                location=[centroid.y, centroid.x],
                radius=5,
                color="darkblue",
                fill=True,
                fill_opacity=0.7,
                tooltip=str(row["country"]),
                popup=folium.Popup(popup, max_width=320),
            ).add_to(m)
            marker_count += 1
        except Exception:
            continue
    m.save(MAPS / "exp11_country_observation_markers.html")
    print(f"Saved marker map with {marker_count} country markers.")


def write_interpretation(df: pd.DataFrame, series: str):
    data = series_frame(df, series)
    latest_year = int(data["TIME_PERIOD"].max()) if not data.empty else None
    with open(OUTPUT / "interpretation_summary.txt", "w", encoding="utf-8") as f:
        f.write("SDG 10 PROJECT — AUTOMATIC SUMMARY\\n")
        f.write(f"Selected series: {series}\\n")
        f.write(f"Series description: {data['SDG series'].iloc[0] if not data.empty else 'N/A'}\\n")
        f.write(f"Latest year in selected series: {latest_year}\\n")
        if not data.empty:
            latest = data[data["TIME_PERIOD"].eq(latest_year)]
            country_avg = latest.groupby("Reference area")["OBS_VALUE"].mean().sort_values(ascending=False)
            f.write(f"Countries represented in latest year: {len(country_avg)}\\n")
            if not country_avg.empty:
                f.write(f"Highest reported country mean: {country_avg.index[0]} ({country_avg.iloc[0]:.4g})\\n")
                f.write(f"Lowest reported country mean: {country_avg.index[-1]} ({country_avg.iloc[-1]:.4g})\\n")
            f.write("\\nInterpretation caution: comparisons are meaningful only within the same SDG series, unit, period and disaggregation. A higher value is not automatically better; consult the indicator definition.\\n")
    print("Saved interpretation_summary.txt")


def main():
    parser = argparse.ArgumentParser(description="Analyze the SDG 10 dataset using DSV Lab Experiments 1–11.")
    parser.add_argument("--input", default="data/sdg10.csv", help="Path to the supplied SDG 10 CSV")
    parser.add_argument("--series", default=None, help="Optional SDG_SERIES code for focused time/country plots")
    parser.add_argument("--no-maps", action="store_true", help="Skip Folium map generation")
    args = parser.parse_args()

    ensure_dirs()
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}\\nCopy your CSV to data/sdg10.csv or pass --input."
        )

    raw = load_data(input_path)
    print("Dataset shape:", raw.shape)
    print("Columns:", raw.columns.tolist())
    print("\\nFirst five rows:")
    print(raw.head().to_string(index=False))

    clean = exp2_cleaning_exploration(raw)
    exp1_statistical_analysis(clean)
    exp3_eda(clean)
    selected_series = choose_series(clean, args.series)
    print("\\nFocused series for time and country comparisons:", selected_series)
    exp4_trend_visualization(clean, selected_series)
    exp5_gridspec_dashboard(clean, selected_series)
    exp6_scatter_bubble_correlation(clean, selected_series)
    exp7_box_violin(clean, selected_series)
    exp8_heatmap_pairplot_kde(clean)
    exp9_bar_box(clean, selected_series)
    if not args.no_maps:
        exp10_choropleth(clean, selected_series)
        exp11_country_marker_map(clean, selected_series)
    write_interpretation(clean, selected_series)
    print("\\nAnalysis completed. Check the outputs/ and outputs/figures and outputs/maps folders.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()