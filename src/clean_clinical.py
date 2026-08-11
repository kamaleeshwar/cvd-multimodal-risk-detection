from pathlib import Path
import pandas as pd
import numpy as np

RAW_PATH = Path("data/raw/clinical_data.xlsx")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUT_DIR / "clinical_clean.csv"

EXPECTED_COLUMNS = [
    "sex", "age", "Smkr", "oldpeak", "fbs", "cp", "restecg", "exang",
    "chol", "trestbps", "diaBP", "BMI", "heartRate", "glucose", "target"
]

CATEGORICAL_COLUMNS = ["sex", "Smkr", "fbs", "cp", "restecg", "exang"]
NUMERIC_COLUMNS = ["age", "oldpeak", "chol", "trestbps", "diaBP", "BMI", "heartRate", "glucose"]
TARGET_COLUMN = "target"


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(col).strip() for col in df.columns]
    return df


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Clinical file not found: {path}")
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    return df


def validate_columns(df: pd.DataFrame):
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")


def convert_target(df: pd.DataFrame) -> pd.DataFrame:
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    df = df[df[TARGET_COLUMN].isin([0, 1])].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return df


def handle_categorical(df: pd.DataFrame) -> pd.DataFrame:
    for col in CATEGORICAL_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode(dropna=True)
            fill_val = int(mode_val.iloc[0]) if not mode_val.empty else 0
            df[col] = df[col].fillna(fill_val)
        df[col] = df[col].astype(int)
    return df


def handle_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median_val = df[col].median()
        if pd.isna(median_val):
            median_val = 0
        df[col] = df[col].fillna(median_val)
    return df


def clip_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def final_order(df: pd.DataFrame) -> pd.DataFrame:
    return df[EXPECTED_COLUMNS].copy()


def main():
    df = load_data(RAW_PATH)
    print("Loaded shape:", df.shape)

    df = clean_column_names(df)
    validate_columns(df)

    before_dup = len(df)
    df = df.drop_duplicates().copy()
    print("Duplicates removed:", before_dup - len(df))

    df = convert_target(df)
    df = handle_categorical(df)
    df = handle_numeric(df)
    df = clip_outliers_iqr(df)

    df = df.dropna().copy()
    df = final_order(df)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nProcessed shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nTarget distribution:")
    print(df[TARGET_COLUMN].value_counts())
    print("\nTarget proportion:")
    print(df[TARGET_COLUMN].value_counts(normalize=True))
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()