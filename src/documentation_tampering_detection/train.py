from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch import nn
from torch.optim import AdamW
from torchvision.models import ResNet18_Weights, resnet18

from data import make_loaders


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(batch_size=4)

    labels = train_loader.dataset.rows["is_attack"].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=2)
    class_weights = len(labels) / (2 * counts)

    model = resnet18(weights=ResNet18_Weights.DEFAULT)

    # Freeze most of the pretrained model.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Fine-tune the final ResNet block and the new classifier.
    model.fc = nn.Linear(model.fc.in_features, 2)

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    model = model.to(device)

    weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 0.00001},
            {"params": model.fc.parameters(), "lr": 0.0001},
        ],
        weight_decay=0.0001,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0

    print("Device:", device)
    print("Training class weights:", class_weights.round(3).tolist())

    for epoch in range(1, 11):
        model.train()
        total_loss = 0.0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(targets)

        model.eval()
        true_labels = []
        attack_scores = []

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                scores = torch.softmax(model(images), dim=1)[:, 1]

                true_labels.extend(targets.tolist())
                attack_scores.extend(scores.cpu().tolist())

        predictions = (np.array(attack_scores) >= 0.5).astype(int)
        balanced_accuracy = balanced_accuracy_score(true_labels, predictions)
        auc = roc_auc_score(true_labels, attack_scores)
        average_loss = total_loss / len(train_loader.dataset)

        print(
            f"Epoch {epoch}/10 | loss={average_loss:.4f} "
            f"| val_balanced_accuracy={balanced_accuracy:.3f} "
            f"| val_roc_auc={auc:.3f}"
        )

        if auc > best_auc:
            best_auc = auc
            torch.save(
                model.state_dict(),
                MODEL_DIR / "resnet18_finetuned.pt",
            )

    print(f"Best validation ROC-AUC: {best_auc:.3f}")
    print("Saved model: models/resnet18_finetuned.pt")


if __name__ == "__main__":
    main()