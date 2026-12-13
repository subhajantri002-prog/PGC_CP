
import torch
import torch.distributed as dist


def all_reduce_average(gradient):
    """Standard dense All-Reduce."""
    result = gradient.clone()

    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    result /= dist.get_world_size()

    return result


def topk_compressed_average(gradient, ratio=0.1):
    """Top-K sparse gradient aggregation."""
    world_size = dist.get_world_size()

    k = max(1, int(gradient.numel() * ratio))

    values, indices = torch.topk(
        gradient.abs(), k
    )

    selected_values = gradient[indices]

    local_data = (
        indices.cpu(),
        selected_values.cpu()
    )

    gathered = [None] * world_size

    dist.all_gather_object(gathered, local_data)

    result = torch.zeros_like(gradient)

    for idx, val in gathered:
        result[idx.to(gradient.device)] += val.to(
            gradient.device
        )

    return result / world_size


def gradient_fusion_average(gradients):
    """Combine multiple gradients into one buffer."""
    shapes = [g.shape for g in gradients]
    sizes = [g.numel() for g in gradients]

    flat = torch.cat([g.reshape(-1) for g in gradients])

    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= dist.get_world_size()

    results = []
    offset = 0

    for shape, size in zip(shapes, sizes):
        results.append(
            flat[offset:offset + size].reshape(shape)
        )
        offset += size

    return results


def quantized_compressed_average(gradient):
    """Int8 quantization followed by distributed aggregation."""
    world_size = dist.get_world_size()

    scale = gradient.abs().max().clamp(min=1e-8) / 127

    quantized = torch.round(
        gradient / scale
    ).clamp(-127, 127).to(torch.int8)

    gathered = [None] * world_size

    dist.all_gather_object(
        gathered,
        (quantized.cpu(), scale.item())
    )

    result = torch.zeros_like(gradient)

    for q, s in gathered:
        result += q.to(gradient.device).float() * s

    return result / world_size


print("GRADIENT AGGREGATION METHODS CREATED!")
