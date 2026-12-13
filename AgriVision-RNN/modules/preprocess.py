
import pandas as pd
import numpy as np
import pickle
import re
from collections import Counter
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
import torch

# Configuration
MAX_VOCAB_SIZE = 5000
MAX_SEQUENCE_LENGTH = 30
BATCH_SIZE = 64

# Load datasets
train_df = pd.read_csv("datasets/agri_vision_train.csv")
test_df = pd.read_csv("datasets/agri_vision_test.csv")

# Text preprocessing
def tokenize(text):
    return re.findall(r"\b\w+\b", str(text).lower())

# Build vocabulary using training data only
counter = Counter()

for text in train_df["text_description"]:
    counter.update(tokenize(text))

vocab = {
    word: idx + 2
    for idx, (word, _) in enumerate(
        counter.most_common(MAX_VOCAB_SIZE - 2)
    )
}

# 0 = Padding, 1 = Unknown
def encode_text(text):
    tokens = tokenize(text)
    ids = [vocab.get(word, 1) for word in tokens]
    ids = ids[:MAX_SEQUENCE_LENGTH]
    ids += [0] * (MAX_SEQUENCE_LENGTH - len(ids))
    return ids

# Sensor columns
sensor_columns = [
    "temperature_c",
    "humidity_percent",
    "soil_moisture_percent",
    "soil_ph"
]

# Fit scaler ONLY on training data
scaler = StandardScaler()

train_sensors = scaler.fit_transform(
    train_df[sensor_columns]
)

test_sensors = scaler.transform(
    test_df[sensor_columns]
)

# Encode labels
labels = {
    "Healthy": 0,
    "Water_Stress": 1,
    "Heat_Stress": 2,
    "Nutrient_Deficiency": 3,
    "Disease_Risk": 4
}

# PyTorch Dataset
class AgriDataset(Dataset):

    def __init__(self, dataframe, sensors):
        self.texts = torch.tensor(
            [encode_text(t) for t in dataframe["text_description"]],
            dtype=torch.long
        )

        self.sensors = torch.tensor(
            sensors, dtype=torch.float32
        )

        self.labels = torch.tensor(
            [labels[x] for x in dataframe["crop_health_label"]],
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.texts[index],
            self.sensors[index],
            self.labels[index]
        )

# Create datasets
train_dataset = AgriDataset(train_df, train_sensors)
test_dataset = AgriDataset(test_df, test_sensors)

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Save preprocessing objects for future experiments
with open("modules/preprocessing_objects.pkl", "wb") as f:
    pickle.dump({
        "vocab": vocab,
        "scaler": scaler,
        "labels": labels,
        "max_sequence_length": MAX_SEQUENCE_LENGTH
    }, f)

print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("Vocabulary size:", len(vocab))
print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))
print("Text tensor shape:", train_dataset.texts.shape)
print("Sensor tensor shape:", train_dataset.sensors.shape)
print("Number of classes:", len(labels))

# Display one sample
print("\nSample:")
print("Text tokens:", train_dataset.texts[0])
print("Sensor values:", train_dataset.sensors[0])
print("Class label:", train_dataset.labels[0])
