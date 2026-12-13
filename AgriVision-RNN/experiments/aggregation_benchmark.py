
import os
import sys
import csv
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from modules.aggregation import (
    all_reduce_average,
    topk_compressed_average,
    gradient_fusion_average,
    quantized_compressed_average
)

TENSOR_SIZE = 65536
FUSION_TENSORS = 8
TOTAL_ELEMENTS = TENSOR_SIZE * FUSION_TENSORS
ITERATIONS = 10
WARMUP = 2


def benchmark(method):
    times = []

    for iteration in range(ITERATIONS + WARMUP):
        dist.barrier()

        start = time.perf_counter()
        method()
        elapsed = time.perf_counter() - start

        timing = torch.tensor([elapsed], dtype=torch.float64)
        dist.all_reduce(timing, op=dist.ReduceOp.MAX)

        if iteration >= WARMUP:
            times.append(timing.item())

    return sum(times) / len(times)


def worker(rank, world_size):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29600"

    torch.set_num_threads(1)

    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size
    )

    torch.manual_seed(42 + rank)

    # Every method processes the same total gradient elements
    gradient = torch.randn(TOTAL_ELEMENTS)

    chunks = list(torch.chunk(gradient, FUSION_TENSORS))

    methods = {
        "All-Reduce": lambda: all_reduce_average(gradient),
        "Top-K Compression": lambda: topk_compressed_average(
            gradient, ratio=0.1
        ),
        "Gradient Fusion": lambda: gradient_fusion_average(chunks),
        "Quantized Aggregation": lambda: quantized_compressed_average(
            gradient
        )
    }

    # Logical payload estimates per worker
    payloads = {
        "All-Reduce": TOTAL_ELEMENTS * 4,
        "Top-K Compression": int(TOTAL_ELEMENTS * 0.1) * 12,
        "Gradient Fusion": TOTAL_ELEMENTS * 4,
        "Quantized Aggregation": TOTAL_ELEMENTS + 4
    }

    results = []

    for name, method in methods.items():
        avg_time = benchmark(method)

        if rank == 0:
            results.append({
                "Workers": world_size,
                "Method": name,
                "Average Time (seconds)": round(avg_time, 6),
                "Logical Payload per Worker (bytes)": payloads[name]
            })

            print(
                f"{name}: {avg_time:.6f} seconds | "
                f"Payload: {payloads[name]} bytes"
            )

    if rank == 0:
        os.makedirs("results", exist_ok=True)

        file_path = "results/aggregation_results.csv"
        file_exists = os.path.exists(file_path)

        with open(file_path, "a", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "Workers",
                    "Method",
                    "Average Time (seconds)",
                    "Logical Payload per Worker (bytes)"
                ]
            )

            if not file_exists:
                writer.writeheader()

            writer.writerows(results)

        print("\nResults saved to:", file_path)

    dist.destroy_process_group()


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2

    if workers not in [2, 4]:
        raise ValueError("Use 2 or 4 workers.")

    print("FAIR GRADIENT AGGREGATION BENCHMARK")
    print("Workers:", workers)
    print("Total gradient elements per method:", TOTAL_ELEMENTS)
    print("Iterations:", ITERATIONS)

    mp.spawn(
        worker,
        args=(workers,),
        nprocs=workers,
        join=True
    )
