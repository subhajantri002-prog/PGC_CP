
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("graphs", exist_ok=True)

df = pd.read_csv("results/distributed_results.csv")

# Training time graph
plt.figure(figsize=(8, 5))
plt.plot(
    df["Workers"],
    df["Training Time"],
    marker="o"
)
plt.xlabel("Number of Workers")
plt.ylabel("Training Time (seconds)")
plt.title("Distributed RNN Training Time")
plt.xticks(df["Workers"])
plt.grid(True)
plt.savefig("graphs/distributed_training_time.png", dpi=300)
plt.close()

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(
    df["Workers"],
    df["Accuracy"],
    marker="o"
)
plt.xlabel("Number of Workers")
plt.ylabel("Test Accuracy (%)")
plt.title("Distributed RNN Test Accuracy")
plt.xticks(df["Workers"])
plt.grid(True)
plt.savefig("graphs/distributed_accuracy.png", dpi=300)
plt.close()

print("GRAPHS SAVED SUCCESSFULLY!")
print("graphs/distributed_training_time.png")
print("graphs/distributed_accuracy.png")
