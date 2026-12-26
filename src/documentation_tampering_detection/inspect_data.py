from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "FantasyID"


def main() -> None:
    for split in ("train","test"):
        data = pd.read_csv(DATA_DIR / f"{split}.csv")
        missing = sum(
            not (DATA_DIR / image_path).is_file()
            for image_path in data["path"]
        )

        print(f"\n{split}: {len(data)} images")
        print("Labels:", data["is_attack"].value_counts().to_dict())
        print("Attack types:", data["attack_type"].value_counts().to_dict())
        print(f"Missing image files: {missing}")


if __name__ == "__main__":
    main()