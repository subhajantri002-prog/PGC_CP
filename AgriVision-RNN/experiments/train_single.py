
import sys
import os
import time
import pickle

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim

from models.rnn_model import AgriRNN
from modules.preprocess import train_loader, test_loader, vocab


# Device
device = torch.device("cpu")

# Model
model = AgriRNN(vocab_size=len(vocab)).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5

print("\nSINGLE-WORKER RNN TRAINING STARTED")

start_time = time.time()

# Training
for epoch in range(epochs):

    model.train()
    total_loss = 0

    for text, sensors, labels in train_loader:

        text = text.to(device)
        sensors = sensors.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(text, sensors)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {avg_loss:.4f}"
    )

training_time = time.time() - start_time

# Testing
model.eval()
correct = 0
total = 0

with torch.no_grad():

    for text, sensors, labels in test_loader:

        outputs = model(text.to(device), sensors.to(device))
        predictions = torch.argmax(outputs, dim=1)

        total += labels.size(0)
        correct += (predictions == labels.to(device)).sum().item()

accuracy = 100 * correct / total

# Save model
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), "results/single_worker_rnn.pth")

print("\nSINGLE-WORKER RESULTS")
print(f"Training Time: {training_time:.2f} seconds")
print(f"Test Accuracy: {accuracy:.2f}%")
print("Model saved successfully!")
