import torch
import gc
import ctypes

def clear_vram():
    print("Pre-clear VRAM usage:")
    # This only works if you have nvidia-smi installed
    import os
    os.system("nvidia-smi --query-gpu=memory.used --format=csv,nounits,noheader")

    # 1. Clear PyTorch Cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    
    # 2. Force Python Garbage Collection
    gc.collect()

    # 3. (Advanced) Force C-level memory release
    libc = ctypes.CDLL("libc.so.6")
    libc.malloc_trim(0)

    print("\nVRAM cleared. Post-clear usage:")
    os.system("nvidia-smi --query-gpu=memory.used --format=csv,nounits,noheader")

if __name__ == "__main__":
    clear_vram()