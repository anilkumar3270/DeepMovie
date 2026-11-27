import pandas as pd

TIMDB = r"data\timdb\TIMDB\1950-2019\bollywood_full.csv"
INDIAN = r"data\indian_50k\indian movies.csv"


def inspect(path, name):
    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    df = pd.read_csv(path, low_memory=False)

    print("\nSHAPE:")
    print(df.shape)

    print("\nCOLUMNS:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")

    print("\nFIRST 3 ROWS:")
    print(df.head(3).to_string())

    print("\nMISSING VALUES:")
    print(df.isna().sum().sort_values(ascending=False).to_string())

    print("\nDUPLICATE ROWS:")
    print(df.duplicated().sum())

    print("\nDATA TYPES:")
    print(df.dtypes.to_string())

    return df


timdb = inspect(TIMDB, "DATASET A — TIMDB")

indian = inspect(INDIAN, "DATASET B — INDIAN MOVIES")