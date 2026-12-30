# Results

GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 610.91, 6141 MiB, [N/A]

Operations per second at the best batch size.

| Set | Implementation | keygen | encaps | decaps |
|---|---|---|---|---|
| 512 | cupqc, default | 2.11M (batch 65536) | 2.14M (batch 65536) | 2.04M (batch 65536) |
| 512 | this, 12 threads | 210k (batch 4096) | 167k (batch 4096) | 124k (batch 4096) |
| 512 | this, 1 thread | 79k (batch 64) | 48k (batch 64) | 38k (batch 64) |
| 512 | this_gpu, interleaved | 8.12M (batch 65536) | 6.79M (batch 65536) | 4.95M (batch 65536) |
| 512 | this_gpu, packed | 7.04M (batch 65536) | 6.56M (batch 65536) | 4.61M (batch 65536) |
| 512 | this_gpu, packed+copy | 2.88M (batch 65536) | 3.29M (batch 65536) | 2.43M (batch 65536) |
| 768 | cupqc, default | 2.05M (batch 65536) | 1.72M (batch 65536) | 1.62M (batch 65536) |
| 768 | this, 12 threads | 130k (batch 4096) | 116k (batch 4096) | 107k (batch 4096) |
| 768 | this, 1 thread | 30k (batch 64) | 28k (batch 64) | 24k (batch 64) |
| 768 | this_gpu, interleaved | 4.57M (batch 65536) | 4.08M (batch 65536) | 3.15M (batch 65536) |
| 768 | this_gpu, packed | 4.08M (batch 65536) | 3.95M (batch 65536) | 2.98M (batch 65536) |
| 768 | this_gpu, packed+copy | 1.60M (batch 16384) | 2.00M (batch 65536) | 1.43M (batch 65536) |
| 1024 | cupqc, default | 1.68M (batch 65536) | 1.36M (batch 65536) | 1.34M (batch 65536) |
| 1024 | this, 12 threads | 86k (batch 4096) | 84k (batch 4096) | 74k (batch 4096) |
| 1024 | this, 1 thread | 21k (batch 64) | 17k (batch 64) | 16k (batch 64) |
| 1024 | this_gpu, interleaved | 2.91M (batch 65536) | 2.70M (batch 65536) | 2.15M (batch 65536) |
| 1024 | this_gpu, packed | 2.63M (batch 65536) | 2.57M (batch 65536) | 2.05M (batch 65536) |
| 1024 | this_gpu, packed+copy | 1.06M (batch 65536) | 1.38M (batch 65536) | 1.03M (batch 65536) |

![throughput](throughput.png)

Estimated share of time per stage in ML-KEM-768 (GPU).

| Stage | keygen | encaps | decaps |
|---|---|---|---|
| sample matrix entry (SHAKE128) | 32% | 25% | 20% |
| sample noise (SHAKE256) | 7% | 6% | 5% |
| NTT | 11% | 4% | 7% |
| inverse NTT | 0% | 14% | 15% |
| multiply and add | 44% | 45% | 47% |
| pack or unpack 12-bit | 2% | 2% | 3% |
| hashing keys (SHA-3), per block | 5% | 4% | 3% |

![stages](stages.png)
