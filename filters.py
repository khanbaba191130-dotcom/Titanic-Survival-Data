import pandas as pd
import numpy as np

def load_data(filepath: str) -> pd.DataFrame:
    """Load and clean the Titanic dataset."""
    df = pd.read_csv(filepath)

    # ── Standardise column names ──────────────────────────────────────────
    df.columns = df.columns.str.strip().str.capitalize()

    # Rename common variants so the rest of the code uses consistent names
    rename_map = {}
    for col in df.columns:
        if col.lower() == "pclass":   rename_map[col] = "Pclass"
        if col.lower() == "sibsp":    rename_map[col] = "SibSp"
        if col.lower() == "parch":    rename_map[col] = "Parch"
        if col.lower() == "embarked": rename_map[col] = "Embarked"
    df.rename(columns=rename_map, inplace=True)

    # ── Clean ─────────────────────────────────────────────────────────────
    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
        df["Age"].fillna(df["Age"].median(), inplace=True)

    if "Embarked" in df.columns:
        df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    if "Fare" in df.columns:
        df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
        df["Fare"].fillna(df["Fare"].median(), inplace=True)

    if "Cabin" in df.columns:
        df["Cabin"].fillna("Unknown", inplace=True)

    # ── Derived features ──────────────────────────────────────────────────
    if "Age" in df.columns:
        df["AgeGroup"] = pd.cut(
            df["Age"],
            bins=[0, 12, 18, 35, 60, 100],
            labels=["Child", "Teen", "Young Adult", "Adult", "Senior"]
        )

    if "Fare" in df.columns:
        df["FareBand"] = pd.cut(
            df["Fare"],
            bins=[0, 10, 30, 100, 600],
            labels=["Low", "Medium", "High", "Very High"]
        )

    if "SibSp" in df.columns and "Parch" in df.columns:
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    return df


def apply_filters(
    df: pd.DataFrame,
    sex_filter: list,
    pclass_filter: list,
    age_range: tuple,
    fare_range: tuple,
    embarked_filter: list,
    search_text: str,
) -> pd.DataFrame:
    """Apply all sidebar filters to the dataframe and return filtered copy."""
    filtered = df.copy()

    if sex_filter and "Sex" in filtered.columns:
        filtered = filtered[filtered["Sex"].isin(sex_filter)]

    if pclass_filter and "Pclass" in filtered.columns:
        filtered = filtered[filtered["Pclass"].isin(pclass_filter)]

    if "Age" in filtered.columns:
        filtered = filtered[
            (filtered["Age"] >= age_range[0]) & (filtered["Age"] <= age_range[1])
        ]

    if "Fare" in filtered.columns:
        filtered = filtered[
            (filtered["Fare"] >= fare_range[0]) & (filtered["Fare"] <= fare_range[1])
        ]

    if embarked_filter and "Embarked" in filtered.columns:
        filtered = filtered[filtered["Embarked"].isin(embarked_filter)]

    if search_text.strip():
        text = search_text.strip().lower()
        mask = filtered.apply(
            lambda col: col.astype(str).str.lower().str.contains(text, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    return filtered
