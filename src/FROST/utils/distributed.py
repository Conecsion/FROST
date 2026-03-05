import os
import torch
import torch.distributed as dist


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if not is_distributed():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    if not is_distributed():
        return 1
    return dist.get_world_size()


def is_main_process() -> bool:
    return get_rank() == 0


def barrier():
    if is_distributed():
        dist.barrier()


def init_distributed(backend: str = "nccl"):
    """
    初始化 torch.distributed
    DeepSpeed 启动时环境变量已经设置好
    """
    if dist.is_initialized():
        return

    if "RANK" not in os.environ:
        # 单卡 / 非分布式
        return

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
    )


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """
    对 scalar / tensor 求跨卡平均
    """
    if not is_distributed():
        return tensor

    tensor = tensor.clone()
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= get_world_size()
    return tensor


def sync_print(*args, **kwargs):
    """
    只在 rank0 打印
    """
    if is_main_process():
        print(*args, **kwargs)
