
import pandas as pd
import os

os.makedirs("results", exist_ok=True)

# Distributed training analysis
training = pd.read_csv("results/distributed_results.csv")

training = training.drop_duplicates(
    subset=["Workers"],
    keep="last"
).sort_values("Workers")

baseline = training.loc[
    training["Workers"] == 1,
    "Training Time"
].iloc[0]

training["Speedup"] = baseline / training["Training Time"]
training["Efficiency (%)"] = (
    training["Speedup"] / training["Workers"]
) * 100

training.to_csv(
    "results/final_training_analysis.csv",
    index=False
)

# Aggregation analysis
aggregation = pd.read_csv("results/aggregation_results.csv")

aggregation = aggregation.drop_duplicates(
    subset=["Workers", "Method"],
    keep="last"
)

aggregation["Payload Reduction (%)"] = (
    1 - aggregation["Logical Payload per Worker (bytes)"]
    / (524288 * 4)
) * 100

aggregation.to_csv(
    "results/final_aggregation_analysis.csv",
    index=False
)

# Display results
print("\nDISTRIBUTED TRAINING ANALYSIS")
print(training.to_string(index=False))

print("\nGRADIENT AGGREGATION ANALYSIS")
print(aggregation.to_string(index=False))

print("\nBEST TRAINING CONFIGURATION")
print(
    training.loc[
        training["Training Time"].idxmin()
    ].to_string()
)

print("\nFASTEST AGGREGATION METHOD BY WORKER COUNT")

for workers in sorted(aggregation["Workers"].unique()):
    subset = aggregation[
        aggregation["Workers"] == workers
    ]

    best = subset.loc[
        subset["Average Time (seconds)"].idxmin()
    ]

    print(
        f"{workers} workers: {best['Method']} "
        f"({best['Average Time (seconds)']} seconds)"
    )

print("\nFINAL ANALYSIS SAVED SUCCESSFULLY!")
