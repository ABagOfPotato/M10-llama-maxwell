# M10-llama-maxwell

Running **Qwen4 35B-A3B** (a 35B-parameter MoE with ~3B active) on **NVIDIA Tesla M10** GPUs
(2016 Maxwell GM107 dies, compute capability 5.0) with a patched **llama.cpp**, and the
results we measured.

## Why this is interesting

The Tesla M10 is a quad-die card: four independent GM107 GPUs (8 GB each) behind an on-card
PLX PCIe switch. Maxwell is long past NVIDIA's support horizon (CUDA 13 dropped it), has no
tensor cores, no `dp4a`, and **no PCIe peer-to-peer (P2P) support at all** - even between dies
on the same card. This project documents what still runs well on that hardware and how.

## Hardware used

- 1-2x Tesla M10 (4 or 8x GM107 dies, 8 GB each)
- Quadro K2200 (4 GB, display) - in earlier sessions
- Xeon E5-2680 v3, 30 GiB DDR4 (quad channel), Ubuntu 26.04
- Driver 580.196.07 (last Maxwell branch), CUDA 12.4 (last Maxwell-capable line)

## Software stack

- llama.cpp `v1.1.0` + 53 patches from [shinbunbun's llama-cpp-p100-patches]
  + h3rb3rn's Maxwell wide-KQ MMVQ kernel (third-party patches, credited below)
- NCCL 2.20.5 built from source for sm_50 (works; not faster than the built-in path here)
- A fix of our own for a deep-context crash in the meta backend (see `meta-tail-fix.patch`)

## Results (llama-bench, sustained unless noted)

![Results summary](docs/results-summary-v6.png)

| Configuration | pp512 (t/s) | tg32 (t/s) |
|---|---:|---:|
| **Linux, 4-die tensor, ub128 + ngram-mod (server config, current best)** | **97.1** | **22.8** |
| Linux, 4-die tensor, ub128 + ngram-mod (-n-match 12) (best tg) | - | **22.8** |
| Windows best (previous session) | 47.73 | 12.11 |
| Windows stock (official binary, no fixes) | 50.32 | 7.86 |
| Linux stock (pristine b13019, no fixes) | 42.35 | 11.98 |
| Linux, 4-die tensor, burst (r1) | **74.46** | **18.30** |
| Linux, 4-die tensor, sustained | ~54 | ~16.9 |
| Linux, 4-die tensor + ngram-mod speculation | - | 19.78 |
| Linux, 6-die tensor | 73.0 | 13.9 |
| Linux, 8-die tensor (generic AllReduce) | 54.8 | 9.0 |
| Linux, 8-die tensor (NCCL 2.20.5) | 57.3 | 12.9 |
| Linux, 8-die layer split | 54.4 | 14.6 |

Key findings:

- **4-die tensor mode is the fastest overall configuration** (~51% over the previous
  Windows best).
- More ranks hurt generation: AllReduce latency grows with rank count because every
  exchange is staged through host RAM (no P2P).
- `GGML_CUDA_ALLREDUCE=internal` (the built-in host-staged path) beats NCCL 2.20.5 in
  llama.cpp.
- KV cache `q8_0` costs ~nothing in speed, halving context memory.
- ngram-mod speculative decoding is a free +14%; MTP speculative decoding is a net loss
  on these GPUs.
- Row split (`-sm row`) is not implemented for the CUDA backend in this llama.cpp version;
  the meta backend's tensor mode (`-sm tensor`) is the modern path.
- IOMMU disabled or enabled makes no difference to P2P: the GPUs themselves do not
  support it (`cudaDeviceCanAccessPeer` = 0 for every pair).

### Tuning wins (2026-12-15, 4x M10, q8_0 KV, 37 W; ub 512 unless noted)

| Step | pp512 (t/s) | tg32 (t/s) |
|---|---:|---:|
| Baseline | 74.4 | 18.2 |
| + MMQ unlocked for MoE on Maxwell | 88.4 | 17.0 |
| + `vmad` dot4 emulation on Maxwell | **102.9** | **18.6** |
| + ubatch 128 instead of 512 | 97.9 | 19.4 |
| + N-rank sm_50 AllReduce, hybrid 64 KB gate | 97.3 | 20.2 |
| + adaptive AllReduce block count (current best) | 97.1 | **21.3** |

Both patches are in `scripts/` (`mmq-maxwell-unlock.patch`, `vmad-maxwell-dot4.patch`).
`vmad` (byte-selector MAC) is accepted by ptxas for sm_50 and replaces the byte-extraction
scalar loop, cutting the dot4 instruction count roughly in half.`n`nContext: moving the 20B n-gram table (`per_layer_token_embd`, ~11.5 GB) to host RAM with `-ot per_layer_token_embd.weight=CPU` costs no measurable speed and frees about 11.5 GB of VRAM. The default server config uses 256k context on that basis; the measured ceiling on 4x M10 is ~416k (q8_0 KV), and 128k remains the safe interactive size. A deep-context crash at ubatch 128 was root-caused to a stack overflow in the meta backend's recursive split-state walk (337 frames x ~25 KB > 8 MB stack) and fixed by raising the stack limit, not by any kernel change.
The internal AllReduce pipeline was also ported from 2 ranks to N ranks and to sm_50 (scripts/allreduce-nrank-sm50.patch, scripts/comm-caller-sm50.patch): used for every tensor it costs ~10% prefill for a small tg gain (88.3 / 20.8), so a 64 KB hybrid size gate is the default. On top of that, sizing the AllReduce kernel's block count to the tensor size (1 block for <=16 KB, 2 for <=64 KB, 8 otherwise) reduced PCIe polling contention: 97.1 / 21.3.


## Tried, no gain (or worse)

Everything below was measured on the M10s and came out equal or slower than the
configuration we kept:

| Attempt | Result | Verdict |
| --- | --- | --- |
| `-sm row` (row split) | not implemented for the CUDA backend (split buffers exist only in SYCL) | impossible |
| NCCL 2.22.3 (Ubuntu package) | crashes with `unhandled cuda error` in `ncclAllReduce` | broken |
| NCCL 2.20.5 source build (sm_50) | works, but 55.8 pp / 16.9 tg vs 74.1 / 18.5 for the built-in path on 4 dies | worse |
| `NCCL_P2P_DISABLE=1` | still crashes | no effect |
| IOMMU disabled | `cudaDeviceCanAccessPeer` still 0 everywhere | no effect |
| GPU P2P in general | GM107 silicon has no peer DMA (verified with CUDA, nvidia-smi and IOMMU off) | impossible |
| ubatch 1024 | ~54.5 pp vs 74 pp at 512 | worse |
| ubatch 256 | ~61 pp vs 74 pp at 512 | worse |
| KV cache f16 vs q8_0 | within ~0.5% both ways | same (q8_0 kept for memory) |
| MTP speculative decoding (`draft-mtp`, n-max 3) | 6.9 tok/s vs 17.4 baseline | much worse |
| DFlash2 speculative decoding (Q8_0 drafter) | 6.2 tok/s vs 14.4 in layer mode; crashes in tensor mode | worse |
| Escher2112 Maxwell MMVQ layout (1 warp x 4 rows) | 16.0-16.2 tg vs 16.4-16.7 | no gain |
| PRMT+XMAD 16-bit dot4 packing | 132 SASS instructions vs 72 for the vmad version | worse |
| CUDA graphs disabled (`GGML_CUDA_DISABLE_GRAPHS=1`) | 74.50/18.07 vs 74.46/18.09 | same |
| `-lzm off` | no throughput change | same |
| 8-die tensor split | 54.8 pp / 9.0 tg (generic) or 12.9 tg (NCCL 2.20.5) vs 16.7 at 4 dies | worse (capacity only) |
| `GGML_CUDA_FORCE_MMQ` for dense ops | 92.5/18.7 at ub128 vs 97.9/19.4 | worse |
| `GGML_CUDA_FORCE_CUBLAS` (dequant + cuBLAS everywhere) | 44.9 pp / 18.2 tg at ub128 vs 97.9 / 19.4 | worse |
| Wider (128-bit) MMVQ weight loads | the wide Maxwell kernel already uses `__ldg(uint4)`; the remaining patterns cannot be merged | already done |
| Manual `LOP3.LUT` bitfield fusion in dequant | no `LOP3` emitted today, but bitfield ops are a small slice vs XMAD/VMAD; kernels are memory-bound | no expected gain |
| Fuse/skip `quantize_row_q8_1` | nvprof: 0.8% of GPU time (2.9 us/call); FORCE_CUBLAS alternative was far worse | no gain |
| Escher2112 Maxwell MMVQ layout (1 warp x 4 rows) | 16.0-16.2 tg vs 16.4-16.7 | no gain |
| L2 prefetch of the next super-block | 97.1 / 21.0 vs 97.1 / 21.3 | no gain |
| Staggered per-rank peer read order in AllReduce | 96.2 / 20.6 vs 97.1 / 21.3 | no gain |
| Two-rows MMVQ kernel (earlier session) | 7.9 tg vs 12.1 | worse |
| b13019 + 23 P100 patches (earlier session) | 50.6 pp / 7.5 tg vs 50.3 / 7.9 stock | no gain |
| Q4_0 requant (earlier session) | needs ~30 GB extra disk and loses the wide Q4_K kernel | not worth it |
| Higher-precision quants Q6_K/Q8_0/F16/F32 (earlier session) | don't fit or read more bytes for no speed gain | worse |

## Repository layout

```
src/                  the winning llama.cpp source tree (patched) with our meta fix applied
meta-tail-fix.patch   our fix for the meta backend deep-context assert
scripts/              helper scripts used during the sessions
SETUP.md              how to rebuild this from scratch (written for an AI agent)
```

## Credits & licenses

This repository is a **fork of [llama.cpp](https://github.com/ggml-org/llama.cpp)** by the
ggml-org contributors (MIT license), based on its `v1.1.0` source tree. Upstream's license
text is preserved at `src/LICENSE`; all original copyright notices remain in the source.

Additional third-party patches carried in the tree:

- P100 patch set: [shinbunbun's llama-cpp-p100-patches]
- Maxwell wide-KQ MMVQ kernel: h3rb3rn

The Qwen4 model weights are **not** included (Apache-2.0, available from Qwen).














