from src.config import CATEGORICAL, FEATURES, ID_COL, PAY_STATUS, TARGET
from src.data_loader import load_data

df = load_data()
print("Shape:", df.shape)
print("Observations >= 25,000:", len(df) >= 25_000)
print("Input features (excl. ID and target):", len(FEATURES), "| > 15:", len(FEATURES) > 15)
print("Missing values total:", int(df.isna().sum().sum()))
print("Duplicate rows (ignoring ID):", int(df.drop(columns=[ID_COL]).duplicated().sum()))
print("Duplicate IDs:", int(df[ID_COL].duplicated().sum()))
print("\nDtypes:\n", df.dtypes.value_counts())
print("\nTarget distribution:\n", df[TARGET].value_counts().sort_index())
print("Default rate: {:.4f}".format(df[TARGET].mean()))
for c in CATEGORICAL + PAY_STATUS:
    print(f"{c} values:", sorted(df[c].unique().tolist()))
print("\nAGE range:", df["AGE"].min(), "-", df["AGE"].max())
print("LIMIT_BAL range:", df["LIMIT_BAL"].min(), "-", df["LIMIT_BAL"].max())