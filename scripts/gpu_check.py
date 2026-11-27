import time
import torch

def ms_per_matmul(device, n, reps=20):
    a = torch.randn(n, n, device=device)    # random n x n matrix, created on that device
    b = torch.randn(n, n, device=device)
    a @ b                                   # warm-up: the first call includes one-off setup
    if device == "mps":
        torch.mps.synchronize()             # wait until the GPU has really finished
    start = time.perf_counter()
    for _ in range(reps):
        a @ b                               # matrix multiplication
    if device == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - start) / reps * 1000

for n in [64, 4096]:
    print(f"{n} x {n}:  CPU {ms_per_matmul('cpu', n):8.3f} ms   GPU {ms_per_matmul('mps', n):8.3f} ms")
