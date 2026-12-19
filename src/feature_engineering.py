import numpy as np
import pandas as pd


REFERENCE_YEAR = 2019


def add_age_and_usage_features(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje starost vozila i prosječnu godišnju kilometražu."""
    df = df.copy()

    df["car_age"] = (REFERENCE_YEAR - df["year"]).clip(lower=0)
    df["km_per_year"] = (df["mileage_km"] / (df["car_age"] + 1)).round(1)

    return df


def add_vehicle_category(df: pd.DataFrame) -> pd.DataFrame:
    """Klasifikuje vozilo na osnovu godišta i segmenta (oldtajmer, sportski, porodični, itd.)."""
    df = df.copy()

    conditions = [
        df["year"] < 1985,
        df["segment"] == "s",
        df["segment"].isin(["e", "f"]),
        df["segment"].isin(["d", "j", "m"]),
        df["segment"].isin(["a", "b", "c"]),
    ]
    choices = [
        "oldtimer",
        "sport",
        "luxury_business",
        "family_suv",
        "city_compact",
    ]

    df["vehicle_category"] = np.select(conditions, choices, default="other")
    return df


def add_relative_mileage_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Računa odnos kilometraže vozila prema medijanu njegovog (year, segment)."""
    df = df.copy()

    seg_year_median = df.groupby(["year", "segment"])["mileage_km"].transform("median")
    # Zamjenjujemo nule sa np.nan radi sigurnog dijeljenja kod potpuno novih vozila
    safe_median = seg_year_median.replace(0, np.nan).fillna(df["mileage_km"].median())

    df["mileage_ratio_to_segment"] = (df["mileage_km"] / safe_median).round(3)
    return df


def add_domain_flags_and_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje kombinaciju marka_model i binarne pokazatelje."""
    df = df.copy()

    df["make_model"] = df["make"] + "_" + df["model"]
    df["is_electric"] = (df["fuel_type"] == "electrocar").astype(int)
    df["is_awd"] = df["drive_unit"].isin(
        ["all-wheel drive", "part-time four-wheel drive"]
    ).astype(int)

    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
 
    df_features = (
        df
        .pipe(add_age_and_usage_features)
        .pipe(add_vehicle_category)
        .pipe(add_relative_mileage_feature)
        .pipe(add_domain_flags_and_interactions)
        .reset_index(drop=True)
    )
 
    return df_features

CLEANED_DATA_PATH = "data/cars_cleaned.csv"
FEATURES_DATA_PATH = "data/cars_features.csv"

def main() -> None:
    """Load cleaned data, build features, and save the feature-engineered dataset."""
    print("Loading cleaned dataset...")
 
    df_cleaned = pd.read_csv(CLEANED_DATA_PATH)
 
    print("Building features...")
 
    df_features = build_features(df_cleaned)
 
    print("Saving feature-engineered dataset...")
 
    df_features.to_csv(FEATURES_DATA_PATH, index=False)
 
    print(f"Feature-engineered dataset saved to: {FEATURES_DATA_PATH}")
    
if __name__ == "__main__":
    main()