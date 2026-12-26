from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from data import DATA_DIR, FantasyIDDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_finetuned.pt"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_data = FantasyIDDataset(DATA_DIR / "test.csv")
    test_loader = DataLoader(
        test_data,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    true_labels = []
    attack_scores = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            scores = torch.softmax(model(images), dim=1)[:, 1]

            true_labels.extend(labels.tolist())
            attack_scores.extend(scores.cpu().tolist())

    y_true = np.array(true_labels)
    y_scores = np.array(attack_scores)
    y_pred = (y_scores >= 0.5).astype(int)

    print("Test images:", len(y_true))
    print("Balanced accuracy:", round(balanced_accuracy_score(y_true, y_pred), 3))
    print("ROC-AUC:", round(roc_auc_score(y_true, y_scores), 3))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["genuine", "attack"],
            zero_division=0,
        )
    )

    attack_types = test_data.rows["attack_type"].fillna("unknown").to_numpy()

    for attack_type in sorted(set(attack_types)):
        mask = attack_types == attack_type
        group_labels = y_true[mask]
        group_predictions = y_pred[mask]

        if group_labels.sum() == 0:
            false_alarm_rate = np.mean(group_predictions == 1)
            print(f"{attack_type} false alarm rate:", round(false_alarm_rate, 3))
        else:
            attack_recall = recall_score(
                group_labels,
                group_predictions,
                zero_division=0,
            )
            print(f"{attack_type} attack recall:", round(attack_recall, 3))


if __name__ == "__main__":
    main()