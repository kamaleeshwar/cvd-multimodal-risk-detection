from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/lifestyle_dataset.csv")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUT_DIR / "lifestyle_cleaned_balanced.csv"

TARGET_COLUMN = "HadHeartAttack"
MAJORITY_TARGET_SIZE = 40000


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Lifestyle file not found: {path}")
    return pd.read_csv(path)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(col).strip() for col in df.columns]
    return df


def standardize_target(df: pd.DataFrame) -> pd.DataFrame:
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.title()
    df = df[df[TARGET_COLUMN].isin(["Yes", "No"])].copy()
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates().copy()
    after = len(df)
    print("Duplicates removed:", before - after)
    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in df.columns if col not in numeric_cols]

    for col in numeric_cols:
        median_val = df[col].median()
        if pd.isna(median_val):
            median_val = 0
        df[col] = df[col].fillna(median_val)

    for col in categorical_cols:
        mode_val = df[col].mode(dropna=True)
        fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
        df[col] = df[col].fillna(fill_val)

    return df


def balance_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df_yes = df[df[TARGET_COLUMN] == "Yes"].copy()
    df_no = df[df[TARGET_COLUMN] == "No"].copy()

    print("\nOriginal target distribution:")
    print(df[TARGET_COLUMN].value_counts())

    if len(df_no) < MAJORITY_TARGET_SIZE:
        raise ValueError(
            f"Requested No-sample size {MAJORITY_TARGET_SIZE} is greater than available No rows {len(df_no)}"
        )

    df_no_down = df_no.sample(n=MAJORITY_TARGET_SIZE, random_state=42)

    df_balanced = pd.concat([df_yes, df_no_down], axis=0)
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    print("\nBalanced target distribution:")
    print(df_balanced[TARGET_COLUMN].value_counts())

    return df_balanced


def save_output(df: pd.DataFrame, output_path: Path):
    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")


def main():
    df = load_data(RAW_PATH)
    print("Loaded shape:", df.shape)

    df = clean_column_names(df)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset")

    df = standardize_target(df)
    df = remove_duplicates(df)
    df = fill_missing_values(df)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum().sum())

    df_balanced = balance_dataset(df)

    print("\nFinal processed shape:", df_balanced.shape)
    print("\nColumns:")
    print(df_balanced.columns.tolist())

    save_output(df_balanced, OUTPUT_FILE)


if __name__ == "__main__":
    main()