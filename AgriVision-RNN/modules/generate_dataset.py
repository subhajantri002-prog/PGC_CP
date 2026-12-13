
import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

DATASET_SIZE = 80000
SAMPLES_PER_CLASS = DATASET_SIZE // 5

profiles = {
    "Healthy": {
        "temp": (24, 31), "humidity": (55, 80),
        "moisture": (45, 75), "ph": (6.0, 7.2),
        "texts": [
            "The crop leaves look green and healthy with steady growth.",
            "Plants show normal development with no visible disease.",
            "The field has good growth and adequate moisture.",
            "Leaves are firm and green with no unusual spots."
        ]
    },
    "Water_Stress": {
        "temp": (29, 38), "humidity": (25, 55),
        "moisture": (8, 30), "ph": (5.8, 7.5),
        "texts": [
            "Leaves are drooping and the soil appears dry.",
            "The crop shows wilting due to insufficient water.",
            "Plants are drying and leaf edges are curling.",
            "The field has low soil moisture and visible water stress."
        ]
    },
    "Heat_Stress": {
        "temp": (36, 43), "humidity": (20, 50),
        "moisture": (25, 55), "ph": (5.8, 7.5),
        "texts": [
            "Leaves show curling and scorching after hot weather.",
            "The crop appears stressed following several hot days.",
            "Leaf tips are burnt due to high temperatures.",
            "The field is experiencing heat-related crop stress."
        ]
    },
    "Nutrient_Deficiency": {
        "temp": (22, 34), "humidity": (40, 75),
        "moisture": (30, 65), "ph": (4.5, 5.7),
        "texts": [
            "Older leaves are yellowing and plant growth is slow.",
            "The crop shows pale leaves and possible nutrient deficiency.",
            "Leaves have yellow patches and plants look weak.",
            "Plant growth is stunted and leaf colour is pale."
        ]
    },
    "Disease_Risk": {
        "temp": (25, 34), "humidity": (75, 95),
        "moisture": (45, 80), "ph": (5.5, 7.0),
        "texts": [
            "Leaves have dark spots and the field is very humid.",
            "Small lesions are visible on leaves.",
            "The crop has unusual leaf spots and damp conditions.",
            "Leaf discoloration and possible fungal symptoms are observed."
        ]
    }
}

records = []

for label, p in profiles.items():
    for _ in range(SAMPLES_PER_CLASS):
        records.append({
            "text_description": np.random.choice(p["texts"]),
            "temperature_c": round(np.random.uniform(*p["temp"]), 2),
            "humidity_percent": round(np.random.uniform(*p["humidity"]), 2),
            "soil_moisture_percent": round(np.random.uniform(*p["moisture"]), 2),
            "soil_ph": round(np.random.uniform(*p["ph"]), 2),
            "crop_health_label": label
        })

df = pd.DataFrame(records)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Stratified 80:20 split
train_parts = []
test_parts = []

for label in profiles:
    class_data = df[df["crop_health_label"] == label]
    train_class = class_data.sample(frac=0.8, random_state=42)
    test_class = class_data.drop(train_class.index)

    train_parts.append(train_class)
    test_parts.append(test_class)

train_df = pd.concat(train_parts).sample(
    frac=1, random_state=42
).reset_index(drop=True)

test_df = pd.concat(test_parts).sample(
    frac=1, random_state=42
).reset_index(drop=True)

Path("datasets").mkdir(exist_ok=True)

df.to_csv("datasets/agri_vision_full.csv", index=False)
train_df.to_csv("datasets/agri_vision_train.csv", index=False)
test_df.to_csv("datasets/agri_vision_test.csv", index=False)

print("DATASET GENERATED SUCCESSFULLY!")
print("Total records:", len(df))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nClass distribution:")
print(df["crop_health_label"].value_counts())

print("\nSample record:")
print(df.iloc[0])
