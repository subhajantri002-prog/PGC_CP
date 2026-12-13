
import os
import sys
import time
import csv

# Add project root to Python path for Windows multiprocessing
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


GLOBAL_BATCH_SIZE = 192
EPOCHS = 5
LEARNING_RATE = 0.001


def train_worker(rank, world_size):

    from models.rnn_model import AgriRNN
    from modules.preprocess import train_loader, test_loader, vocab

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"

    torch.set_num_threads(1)
    torch.manual_seed(42)

    # Initialize distributed process group
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size
    )

    try:
        device = torch.device("cpu")

        # Divide training data among workers
        train_sampler = DistributedSampler(
            train_loader.dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=42
        )

        local_batch_size = GLOBAL_BATCH_SIZE // world_size

        worker_loader = DataLoader(
            train_loader.dataset,
            batch_size=local_batch_size,
            sampler=train_sampler,
            num_workers=0
        )

        # Create identical RNN model on every worker
        model = AgriRNN(
            vocab_size=len(vocab)
        ).to(device)

        model = DDP(model)

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        if rank == 0:
            print(f"\nDISTRIBUTED TRAINING STARTED")
            print(f"Workers: {world_size}")
            print(f"Global batch size: {GLOBAL_BATCH_SIZE}")
            print(f"Local batch size: {local_batch_size}")

        dist.barrier()
        start_time = time.time()

        # Training loop
        for epoch in range(EPOCHS):

            model.train()
            train_sampler.set_epoch(epoch)

            total_loss = 0.0

            for text, sensors, labels in worker_loader:

                text = text.to(device)
                sensors = sensors.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs = model(text, sensors)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            # Average loss across workers
            loss_tensor = torch.tensor(
                total_loss / len(worker_loader),
                dtype=torch.float32
            )

            dist.all_reduce(
                loss_tensor,
                op=dist.ReduceOp.SUM
            )

            average_loss = loss_tensor.item() / world_size

            if rank == 0:
                print(
                    f"Epoch [{epoch + 1}/{EPOCHS}], "
                    f"Loss: {average_loss:.4f}"
                )

        dist.barrier()
        elapsed = time.time() - start_time

        # Use maximum worker time as training time
        time_tensor = torch.tensor(elapsed)

        dist.all_reduce(
            time_tensor,
            op=dist.ReduceOp.MAX
        )

        training_time = time_tensor.item()

        # Test only on rank 0
        if rank == 0:

            model.eval()
            correct = 0
            total = 0

            with torch.no_grad():

                for text, sensors, labels in test_loader:

                    outputs = model.module(
                        text.to(device),
                        sensors.to(device)
                    )

                    predictions = torch.argmax(outputs, dim=1)

                    total += labels.size(0)
                    correct += (
                        predictions == labels.to(device)
                    ).sum().item()

            accuracy = 100 * correct / total

            os.makedirs("results", exist_ok=True)

            torch.save(
                model.module.state_dict(),
                f"results/distributed_{world_size}_workers.pth"
            )

            # Save benchmark result
            file_exists = os.path.exists(
                "results/distributed_results.csv"
            )

            with open(
                "results/distributed_results.csv",
                "a",
                newline=""
            ) as file:

                writer = csv.writer(file)

                if not file_exists:
                    writer.writerow([
                        "Workers",
                        "Global Batch Size",
                        "Training Time",
                        "Accuracy"
                    ])

                writer.writerow([
                    world_size,
                    GLOBAL_BATCH_SIZE,
                    round(training_time, 2),
                    round(accuracy, 2)
                ])

            print("\nDISTRIBUTED RESULTS")
            print(f"Workers: {world_size}")
            print(f"Training Time: {training_time:.2f} seconds")
            print(f"Test Accuracy: {accuracy:.2f}%")
            print("Model saved successfully!")

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(
            "Usage: python experiments/train_distributed.py "
            "<number_of_workers>"
        )
        sys.exit(1)

    workers = int(sys.argv[1])

    if workers not in [1, 2, 4, 6, 8]:
        print("Choose workers: 1, 2, 4, 6, or 8")
        sys.exit(1)

    if GLOBAL_BATCH_SIZE % workers != 0:
        print("Global batch size must be divisible by workers.")
        sys.exit(1)

    mp.spawn(
        train_worker,
        args=(workers,),
        nprocs=workers,
        join=True
    )
