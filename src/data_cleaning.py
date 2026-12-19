import re
import pandas as pd
import numpy as np


RAW_DATA_PATH = "data/cars.csv"
CLEANED_DATA_PATH = "data/cars_cleaned.csv"

MISSING_LIKE_VALUES = ["NaN", "nan", "NAN", "NULL", "null", "Null", "None", "none", "NONE", "?", "-", "", " "]
REFERENCE_YEAR = 2019
AVG_ANNUAL_KM = 9000


def standardize_columns_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    new_columns = []
 
    for col in df.columns:
        clean_col = col.strip().lower()
    
        new_columns.append(clean_col)
 
    df.columns = new_columns
      
    """Preimenuje kolone sa zagradama i čisti suvišne razmake u tekstualnim kolonama."""
    df = df.rename(
        columns={
            "mileage(kilometers)": "mileage_km",
            "volume(cm3)": "volume_cm3",
            "priceusd": "priceUSD"
        }
    )

    return df

def strip_string_values(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    for col in text_columns:
        df[col] = df[col].astype("string").str.strip().str.lower()
 
    return df

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Uklanja potpuno identične redove."""
    return df.drop_duplicates().reset_index(drop=True)

def replace_missing_like_values(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    df = df.replace(list(MISSING_LIKE_VALUES), pd.NA)
 
    return df

def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    numeric_columns = [
        "year",
        "mileage_km",
        "volume_cm3"]
 
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
 
    return df

def remove_rows_with_missing_target(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    df = df.dropna(subset=["priceUSD"])
 
    return df

def impute_categorical_by_model(df: pd.DataFrame) -> pd.DataFrame:
    """Dopunjava nedostajuće vrijednosti u segment i drive_unit na osnovu (make, model)."""
    df = df.copy()

    for col in ["segment", "drive_unit"]:
        mode_map = (
            df.dropna(subset=[col])
            .groupby(["make", "model"])[col]
            .agg(lambda s: s.mode().iloc[0])
        )

        missing_mask = df[col].isna()
        mapped_values = (
            df.loc[missing_mask].set_index(["make", "model"]).index.map(mode_map)
        )
        df.loc[missing_mask, col] = mapped_values.values

        df[col] = df[col].fillna("unknown")

    return df


def clean_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Čisti zapreminu motora (volume_cm3) na osnovu nalaza iz EDA analize."""
    df = df.copy()

    # 1. Električna vozila nemaju motor sa unutrašnjim sagorijevanjem -> 0 cm3
    df.loc[df["fuel_type"] == "electrocar", "volume_cm3"] = 0.0

    # 2. Greška viška nule (> 8000 cm3, npr. 20000 -> 2000)
    over_8000_mask = df["volume_cm3"] > 8000
    df.loc[over_8000_mask, "volume_cm3"] = df.loc[over_8000_mask, "volume_cm3"] / 10.0

    # 3. Nerealno male vrijednosti (< 600 cm3 kod ne-električnih vozila) -> NaN
    invalid_small_mask = (df["fuel_type"] != "electrocar") & (df["volume_cm3"] < 600)
    df.loc[invalid_small_mask, "volume_cm3"] = np.nan

    # 4. Imputacija medijanom po (make, model), zatim po make, pa globalnim medijanom
    non_electric_mask = df["fuel_type"] != "electrocar"
    model_medians = (
        df[non_electric_mask]
        .groupby(["make", "model"])["volume_cm3"]
        .transform("median")
    )
    df.loc[non_electric_mask, "volume_cm3"] = df.loc[
        non_electric_mask, "volume_cm3"
    ].fillna(model_medians)

    make_medians = (
        df[non_electric_mask].groupby("make")["volume_cm3"].transform("median")
    )
    df.loc[non_electric_mask, "volume_cm3"] = df.loc[
        non_electric_mask, "volume_cm3"
    ].fillna(make_medians)

    global_median = df.loc[non_electric_mask, "volume_cm3"].median()
    df.loc[non_electric_mask, "volume_cm3"] = df.loc[
        non_electric_mask, "volume_cm3"
    ].fillna(global_median)

    return df


def clean_mileage(df: pd.DataFrame) -> pd.DataFrame:
    """Čisti kilometražu (mileage_km) koristeći unos u hiljadama i medijan po (year, segment)."""
    df = df.copy()

    # 1. Vozila starija od 2018. sa kilometražom 1–999 km su unesena u hiljadama -> * 1000
    in_thousands_mask = (
        (df["year"] < 2018)
        & (df["mileage_km"] >= 1)
        & (df["mileage_km"] < 1000)
    )
    df.loc[in_thousands_mask, "mileage_km"] = (
        df.loc[in_thousands_mask, "mileage_km"] * 1000.0
    )

    # 2. Nule (kod vozila starijih od 2018.) i ekstremne vrijednosti (> 1.000.000 km) -> NaN
    zero_old_mask = (df["year"] < 2018) & (df["mileage_km"] == 0)
    extreme_high_mask = df["mileage_km"] > 1_000_000
    df.loc[zero_old_mask | extreme_high_mask, "mileage_km"] = np.nan

    # 3a. Imputacija medijanom po kombinaciji (year, segment)
    year_seg_medians = df.groupby(["year", "segment"])["mileage_km"].transform("median")
    df["mileage_km"] = df["mileage_km"].fillna(year_seg_medians)

    # 3b. Rezervno popunjavanje medijanom samo po godištu (year) za rijetke kombinacije
    year_medians = df.groupby("year")["mileage_km"].transform("median")
    df["mileage_km"] = df["mileage_km"].fillna(year_medians)

    # 4. Krajnja rezervna procjena (starost * 9.000 km) ako za neko rijetko godište nema podataka
    fallback_mileage = (REFERENCE_YEAR - df["year"]).clip(lower=0) * AVG_ANNUAL_KM
    df["mileage_km"] = df["mileage_km"].fillna(fallback_mileage)

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Glavni pipeline za čišćenje skupa podataka polovnih automobila."""
    df_clean = (
        df
        .pipe(standardize_columns_names)
        .pipe(strip_string_values)
        .pipe(remove_duplicates)
        .pipe(replace_missing_like_values)
        .pipe(convert_numeric_columns)
        .pipe(remove_rows_with_missing_target)
        .pipe(impute_categorical_by_model)
        .pipe(clean_volume)
        .pipe(clean_mileage)
        .reset_index(drop=True)
    )

    return df_clean

def main() -> None:
    """Load raw data, clean it, and save the cleaned dataset."""
    print("Loading raw dataset...")
 
    df_raw = pd.read_csv(RAW_DATA_PATH)
 
    print("Cleaning dataset...")
 
    df_cleaned = clean(df_raw)
 
    print("Saving cleaned dataset...")
 
    df_cleaned.to_csv(CLEANED_DATA_PATH, index=False)
 
    print(f"Cleaned dataset saved to: {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    main()
