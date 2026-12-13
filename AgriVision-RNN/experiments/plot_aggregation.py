
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("graphs", exist_ok=True)

df = pd.read_csv("results/aggregation_results.csv")

# Graph 1: Aggregation execution time
pivot_time = df.pivot(
    index="Method",
    columns="Workers",
    values="Average Time (seconds)"
)

pivot_time.plot(kind="bar", figsize=(10, 6))

plt.title("Gradient Aggregation Execution Time")
plt.xlabel("Aggregation Method")
plt.ylabel("Average Time (seconds)")
plt.xticks(rotation=20)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("graphs/aggregation_execution_time.png", dpi=300)
plt.close()

# Graph 2: Logical payload comparison
payload = df.groupby("Method")[
    "Logical Payload per Worker (bytes)"
].first()

payload.plot(kind="bar", figsize=(9, 5))

plt.title("Logical Gradient Payload Comparison")
plt.xlabel("Aggregation Method")
plt.ylabel("Payload (bytes)")
plt.xticks(rotation=20)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("graphs/aggregation_payload.png", dpi=300)
plt.close()

print("AGGREGATION GRAPHS SAVED SUCCESSFULLY!")
print("graphs/aggregation_execution_time.png")
print("graphs/aggregation_payload.png")
