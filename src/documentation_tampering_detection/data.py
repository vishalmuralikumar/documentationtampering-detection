from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "FantasyID"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]
)


class FantasyIDDataset(Dataset):
    def __init__(self, csv_path: Path) -> None:
        self.rows = pd.read_csv(csv_path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows.iloc[index]
        image_path = DATA_DIR / row["path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = IMAGE_TRANSFORM(image)

        label = int(row["is_attack"])
        return image, label


def make_loaders(batch_size: int = 4) -> tuple[DataLoader, DataLoader]:
    train_data = FantasyIDDataset(PROCESSED_DIR / "train_split.csv")
    val_data = FantasyIDDataset(PROCESSED_DIR / "val_split.csv")

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=0
    )
    return train_loader, val_loader


if __name__ == "__main__":
    train_loader, _ = make_loaders()
    images, labels = next(iter(train_loader))
    print("Image batch shape:", tuple(images.shape))
    print("Labels:", labels.tolist())