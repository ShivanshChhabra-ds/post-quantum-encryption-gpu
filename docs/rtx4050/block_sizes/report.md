# Results

GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 610.91, 6141 MiB, [N/A]

Operations per second at the best batch size.

| Set | Implementation | keygen | encaps | decaps |
|---|---|---|---|---|
| 512 | cupqc, 256 threads | 1.65M (batch 65536) | 1.57M (batch 65536) | 1.16M (batch 16384) |
| 512 | cupqc, 32 threads | 2.56M (batch 65536) | 1.98M (batch 16384) | 1.76M (batch 16384) |
| 512 | cupqc, 64 threads | 1.69M (batch 65536) | 1.62M (batch 65536) | 1.46M (batch 65536) |
| 512 | cupqc, default | 1.68M (batch 65536) | 1.65M (batch 16384) | 1.55M (batch 16384) |
| 512 | this_gpu, interleaved | 7.36M (batch 65536) | 4.76M (batch 65536) | 3.43M (batch 65536) |
| 512 | this_gpu, packed | 5.03M (batch 65536) | 4.56M (batch 65536) | 3.36M (batch 65536) |
| 512 | this_gpu, packed+copy | 2.91M (batch 65536) | 3.31M (batch 65536) | 2.32M (batch 65536) |
| 768 | cupqc, 256 threads | 833k (batch 65536) | 735k (batch 65536) | 697k (batch 65536) |
| 768 | cupqc, 32 threads | 1.86M (batch 4096) | 1.47M (batch 65536) | 1.31M (batch 16384) |
| 768 | cupqc, 64 threads | 1.44M (batch 65536) | 1.31M (batch 65536) | 1.20M (batch 65536) |
| 768 | cupqc, default | 1.58M (batch 65536) | 1.34M (batch 16384) | 1.25M (batch 16384) |
| 768 | this_gpu, interleaved | 3.31M (batch 65536) | 2.88M (batch 65536) | 2.16M (batch 65536) |
| 768 | this_gpu, packed | 2.88M (batch 65536) | 2.67M (batch 65536) | 2.22M (batch 65536) |
| 768 | this_gpu, packed+copy | 1.55M (batch 65536) | 1.80M (batch 65536) | 1.31M (batch 65536) |
| 1024 | cupqc, 256 threads | 651k (batch 65536) | 601k (batch 16384) | 570k (batch 16384) |
| 1024 | cupqc, 32 threads | 1.31M (batch 65536) | 1.09M (batch 16384) | 970k (batch 16384) |
| 1024 | cupqc, 64 threads | 1.16M (batch 4096) | 1.04M (batch 16384) | 961k (batch 65536) |
| 1024 | cupqc, default | 1.24M (batch 65536) | 1.05M (batch 16384) | 1.01M (batch 16384) |
| 1024 | this_gpu, interleaved | 2.11M (batch 65536) | 1.90M (batch 65536) | 1.54M (batch 65536) |
| 1024 | this_gpu, packed | 1.92M (batch 65536) | 1.82M (batch 65536) | 1.50M (batch 65536) |
| 1024 | this_gpu, packed+copy | 1.21M (batch 65536) | 1.26M (batch 65536) | 1.00M (batch 65536) |

![throughput](throughput.png)

Estimated share of time per stage in ML-KEM-768 (GPU).

| Stage | keygen | encaps | decaps |
|---|---|---|---|
| sample matrix entry (SHAKE128) | 29% | 23% | 19% |
| sample noise (SHAKE256) | 6% | 6% | 5% |
| NTT | 14% | 6% | 9% |
| inverse NTT | 0% | 15% | 15% |
| multiply and add | 44% | 46% | 47% |
| pack or unpack 12-bit | 1% | 1% | 2% |
| hashing keys (SHA-3), per block | 5% | 4% | 3% |

![stages](stages.png)
