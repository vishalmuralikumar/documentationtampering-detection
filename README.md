# FantasyID Document Tampering Detection

A local computer-vision research project that classifies FantasyID images as genuine or digitally manipulated. It also examines how detection changes across attack types.

## Research question

Can a model trained on combined face-and-text edits detect different, unseen document attacks?

## Dataset

This project uses the FantasyID document-forgery dataset. The project creates a grouped validation split from `train.csv`; the provided `test.csv` is kept for final evaluation.

- Training split: 1,512 images
- Validation split: 387 images
- Test split: 1,385 images

The dataset files are not included in this repository. Download them from the [Idiap FantasyID page](https://www.idiap.ch/en/dataset/fantasyid), extract the archive into `data/raw/FantasyID`, and follow the dataset’s license and citation terms. See the [FantasyID paper](https://arxiv.org/abs/2507.20808).

## Model and training

- ResNet18 initialized with pretrained ImageNet weights
- Images resized to 384 × 384
- Final ResNet block and classification layer fine-tuned
- Class-weighted cross-entropy to account for the training label imbalance
- Checkpoint selected using validation ROC-AUC

## Results

The best validation ROC-AUC was **0.951**. On the held-out test set, the model performed much worse:

| Test measure | Result |
|---|---:|
| Accuracy | 0.30 |
| Genuine recall | 0.61 |
| Attack recall | 0.22 |
| Text-attack recall | 0.119 |
| Face-attack recall | 0.853 |
| False-alarm rate on genuine images | 0.393 |

These results show a large generalization gap. The model detects face attacks more often than text attacks and flags some genuine images as manipulated. This is a research prototype, not a document-verification system.

## Run locally

After placing the dataset in `data/raw/FantasyID`:

```powershell
uv sync
uv run python src/documentation_tampering_detection/prepare_splits.py
uv run python src/documentation_tampering_detection/train.py
uv run python src/documentation_tampering_detection/evaluate.py
uv run streamlit run src/documentation_tampering_detection/app.py
```

The Streamlit demo runs locally. It displays the model’s estimated manipulation score and its known limitations.