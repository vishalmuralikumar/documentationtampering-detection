from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "FantasyID"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def get_card_group(image_path: str) -> str:
    name = Path(image_path).stem

    for suffix in ("-d1", "-d2"):
        if name.endswith(suffix):
            return name[: -len(suffix)]

    return name


def main() -> None:
    data = pd.read_csv(DATA_DIR / "train.csv")
    groups = data["path"].map(get_card_group)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    train_indices, val_indices = next(
        splitter.split(data, data["is_attack"].astype(int), groups)
    )

    train_data = data.iloc[train_indices]
    val_data = data.iloc[val_indices]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_data.to_csv(OUTPUT_DIR / "train_split.csv", index=False)
    val_data.to_csv(OUTPUT_DIR / "val_split.csv", index=False)

    print("Training rows:", len(train_data))
    print("Training labels:", train_data["is_attack"].value_counts().to_dict())
    print("Validation rows:", len(val_data))
    print("Validation labels:", val_data["is_attack"].value_counts().to_dict())
    print("Shared card groups:", len(set(groups.iloc[train_indices]) & set(groups.iloc[val_indices])))


if __name__ == "__main__":
    main()