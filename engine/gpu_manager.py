import gc
import shutil
from typing import Dict, Any, List, Callable, Optional
from concurrent.futures import ThreadPoolExecutor

try:
    import torch
except ImportError:
    torch = None

from config import WORK_ROOT, TEMP_ROOT


def flush_vram():
    """Aggressively clears PyTorch CUDA memory across all GPUs between pipeline stages."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            with torch.cuda.device(idx):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
    gc.collect()


def get_available_devices() -> List[str]:
    if torch is not None and torch.cuda.is_available():
        count = torch.cuda.device_count()
        return [f"cuda:{i}" for i in range(count)]
    return ["cpu"]


def get_system_telemetry() -> Dict[str, Any]:
    """Returns live GB disk space for /kaggle/working & /kaggle/temp plus Dual GPU VRAM stats."""
    work_total, work_used, work_free = shutil.disk_usage(str(WORK_ROOT))
    temp_total, temp_used, temp_free = shutil.disk_usage(str(TEMP_ROOT))

    gpus = []
    if torch is not None and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free_b, total_b = torch.cuda.mem_get_info(i)
            used_b = total_b - free_b
            gpus.append({
                "id": i,
                "name": torch.cuda.get_device_name(i),
                "used_gb": round(used_b / (1024 ** 3), 2),
                "total_gb": round(total_b / (1024 ** 3), 2),
                "free_gb": round(free_b / (1024 ** 3), 2),
            })

    return {
        "working_disk": {
            "used_gb": round(work_used / (1024 ** 3), 2),
            "free_gb": round(work_free / (1024 ** 3), 2),
            "total_gb": round(work_total / (1024 ** 3), 2),
        },
        "temp_disk": {
            "used_gb": round(temp_used / (1024 ** 3), 2),
            "free_gb": round(temp_free / (1024 ** 3), 2),
            "total_gb": round(temp_total / (1024 ** 3), 2),
        },
        "gpus": gpus,
    }


def run_parallel_on_gpus(
    items: List[Any],
    worker_fn: Callable[[Any, str], Any],
    on_item_done: Optional[Callable[[Any, Any], None]] = None,
) -> List[Any]:
    """
    Distributes shot tasks across Dual T4 GPUs (cuda:0 and cuda:1) simultaneously.
    Falls back cleanly to single GPU or CPU if only 1 device exists.
    """
    devices = get_available_devices()
    if not items:
        return []

    if len(devices) <= 1:
        dev = devices[0]
        results = []
        for item in items:
            res = worker_fn(item, dev)
            results.append(res)
            if on_item_done:
                on_item_done(item, res)
        return results

    buckets = {dev: [] for dev in devices}
    for idx, item in enumerate(items):
        buckets[devices[idx % len(devices)]].append((idx, item))

    ordered_results = [None] * len(items)

    def _bucket_runner(dev: str, indexed_items: List[tuple]):
        for orig_idx, item in indexed_items:
            res = worker_fn(item, dev)
            ordered_results[orig_idx] = res
            if on_item_done:
                on_item_done(item, res)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [
            pool.submit(_bucket_runner, dev, b_items)
            for dev, b_items in buckets.items()
            if b_items
        ]
        for f in futures:
            f.result()

    return ordered_results
