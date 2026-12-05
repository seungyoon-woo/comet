"""GPU memory management utilities for handling OOM errors."""

import torch
import gc
import logging
from typing import Optional, Callable, Any, List, Dict
import time

logger = logging.getLogger(__name__)


def clear_gpu_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        logger.info(f"GPU memory after cleanup - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")


def handle_oom_error(func: Callable) -> Callable:
    def wrapper(*args, **kwargs):
        max_retries = kwargs.pop('oom_retries', 3)
        retry_delay = kwargs.pop('oom_retry_delay', 2.0)

        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except torch.cuda.OutOfMemoryError as e:
                logger.warning(f"OOM Error on attempt {attempt + 1}/{max_retries}: {str(e)}")

                if attempt < max_retries - 1:
                    clear_gpu_memory()
                    time.sleep(retry_delay)

                    if 'batch_size' in kwargs:
                        original_batch_size = kwargs['batch_size']
                        kwargs['batch_size'] = max(1, kwargs['batch_size'] // 2)
                        logger.info(f"Reducing batch size from {original_batch_size} to {kwargs['batch_size']}")
                else:
                    raise

        return None

    return wrapper


class GPUMemoryManager:

    def __init__(self,
                 reserve_memory_gb: float = 0.5,
                 clear_on_enter: bool = True,
                 clear_on_exit: bool = True,
                 max_memory_fraction: Optional[float] = None):

        self.reserve_memory_gb = reserve_memory_gb
        self.clear_on_enter = clear_on_enter
        self.clear_on_exit = clear_on_exit
        self.max_memory_fraction = max_memory_fraction
        self.original_memory_fraction = None

    def __enter__(self):
        if self.clear_on_enter:
            clear_gpu_memory()

        if self.max_memory_fraction is not None and torch.cuda.is_available():
            self.original_memory_fraction = torch.cuda.get_per_process_memory_fraction()
            torch.cuda.set_per_process_memory_fraction(self.max_memory_fraction)
            logger.info(f"Set GPU memory fraction to {self.max_memory_fraction}")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is torch.cuda.OutOfMemoryError:
            logger.error(f"OOM Error in context: {exc_val}")
            clear_gpu_memory()

        if self.original_memory_fraction is not None and torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(self.original_memory_fraction)

        if self.clear_on_exit:
            clear_gpu_memory()

        return False


def allocate_gpu_memory_safely(model: torch.nn.Module,
                             device: torch.device,
                             max_retries: int = 3) -> torch.nn.Module:
    for attempt in range(max_retries):
        try:
            return model.to(device)
        except torch.cuda.OutOfMemoryError as e:
            logger.warning(f"OOM during model allocation (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                clear_gpu_memory()
                time.sleep(2)
            else:
                raise

    return model


def list_gpu_tensors(min_size_mb: float = 0.1) -> List[Dict[str, Any]]:
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available")
        return []

    gpu_tensors = []
    min_size_bytes = min_size_mb * 1024 * 1024

    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj):
                tensor = obj
            elif hasattr(obj, 'data') and torch.is_tensor(obj.data):
                tensor = obj.data
            else:
                continue

            if tensor.is_cuda:
                memory_bytes = tensor.numel() * tensor.element_size()

                if memory_bytes < min_size_bytes:
                    continue

                memory_mb = memory_bytes / (1024 * 1024)
                memory_gb = memory_bytes / (1024 * 1024 * 1024)

                var_name = "Unknown"
                referrers = gc.get_referrers(obj)
                for ref in referrers:
                    if isinstance(ref, dict):
                        for name, value in ref.items():
                            if value is obj:
                                var_name = name
                                break

                tensor_info = {
                    "variable_name": var_name,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "device": str(tensor.device),
                    "memory_mb": memory_mb,
                    "memory_gb": memory_gb,
                    "requires_grad": tensor.requires_grad,
                    "is_leaf": tensor.is_leaf,
                }

                gpu_tensors.append(tensor_info)

        except Exception as e:
            continue

    gpu_tensors.sort(key=lambda x: x['memory_mb'], reverse=True)

    return gpu_tensors


def print_gpu_tensors(min_size_mb: float = 0.1, top_k: Optional[int] = None) -> None:
    tensors = list_gpu_tensors(min_size_mb)

    if not tensors:
        print("No GPU tensors found")
        return

    if top_k:
        tensors = tensors[:top_k]

    print("\n" + "="*120)
    print(f"{'Variable Name':<30} {'Shape':<30} {'Memory':<15} {'Dtype':<15} {'Device':<15} {'Grad':<5}")
    print("="*120)

    total_memory_gb = 0

    for tensor in tensors:
        var_name = tensor['variable_name'][:28] + ".." if len(tensor['variable_name']) > 30 else tensor['variable_name']
        shape_str = str(tensor['shape'])[:28] + ".." if len(str(tensor['shape'])) > 30 else str(tensor['shape'])

        if tensor['memory_gb'] >= 1.0:
            memory_str = f"{tensor['memory_gb']:.2f} GB"
        else:
            memory_str = f"{tensor['memory_mb']:.2f} MB"

        grad_str = "Yes" if tensor['requires_grad'] else "No"

        print(f"{var_name:<30} {shape_str:<30} {memory_str:<15} {tensor['dtype']:<15} {tensor['device']:<15} {grad_str:<5}")

        total_memory_gb += tensor['memory_gb']

    print("="*120)
    print(f"Total GPU memory used by tensors: {total_memory_gb:.2f} GB")
    print(f"Number of tensors: {len(tensors)}")

    if torch.cuda.is_available():
        allocated_gb = torch.cuda.memory_allocated() / 1024**3
        reserved_gb = torch.cuda.memory_reserved() / 1024**3
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

        print(f"\nOverall GPU Memory Stats:")
        print(f"  Allocated: {allocated_gb:.2f} GB")
        print(f"  Reserved:  {reserved_gb:.2f} GB")
        print(f"  Total:     {total_gb:.2f} GB")
        print(f"  Free:      {total_gb - allocated_gb:.2f} GB")


def get_gpu_memory_info() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}

    return {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "current_device": torch.cuda.current_device(),
        "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
        "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
        "total_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
        "free_gb": (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()) / 1024**3
    }
