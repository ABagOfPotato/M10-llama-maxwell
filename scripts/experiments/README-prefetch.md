# Experiment: L2 software prefetch in the wide Maxwell MMVQ kernel

Measured 2026-12-15 on 4x Tesla M10 (tensor split, ub 128, q8_0 KV, 37 W):

| Config | pp512 | tg32 |
|---|---:|---:|
| baseline | 97.1 | 21.3 |
| `prefetch.global.L2` next super-block | 97.1 | 21.0 |

No gain - the weight stream is bandwidth-bound, so warming L2 does not help.

Kept for future reference: if the per-die bandwidth situation changes (e.g. a
different GPU/memory configuration where the kernel becomes latency-bound with
spare bandwidth), this is the change to re-test.

Apply with:

```
git apply scripts/experiments/prefetch-next-superblock.patch
```

(build flag: define `GGML_CUDA_WIDE_NO_PREFETCH` to A/B it off without reverting)
