# Assignment 1 — Animal Face Classification

Fine-tuned a CNN for multi-class animal face classification on the [Animal Face dataset](https://www.kaggle.com/datasets/andrewmvd/animal-faces).

## Architecture

Custom CNN (`Animal_Classification_Network.py`) with convolutional blocks, batch normalization, and dropout — trained from scratch with cross-entropy loss and the Adam optimizer.

## Files

| File | Description |
|------|-------------|
| `code/Animal_Classification_Network.py` | CNN model definition |
| `code/animal_face_dataset.py` | Dataset loader with augmentations |
| `code/train.py` | Training loop |
| `code/test.py` | Evaluation and predictions |
| `requirements.txt` | Python dependencies |

## Running

```bash
pip install -r requirements.txt

# train
python code/train.py

# evaluate
python code/test.py
```

> Dataset (`AnimalFace/`) not included — download from Kaggle and place at `AnimalFace/`.
