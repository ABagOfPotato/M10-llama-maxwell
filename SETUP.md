# SETUP.md - rebuilding this project from scratch

Instructions for an AI agent (or human) to reproduce this setup on someone's machine.
Read `README.md` first for context. You should adapt paths to the host you are working on
and confirm risky steps (driver installs, reboots) with the owner before running them.

## Target

Run Qwen4 35B-A3B GGUF on NVIDIA Maxwell GPUs (Tesla M10, sm_50) with the patched
llama.cpp in `src/`.

## 0. Hardware expectations

- One or more Tesla M10 cards (each card = 4 independent GM107 dies, 8 GB each).
- Any additional CUDA GPU (e.g. Quadro K2200, RTX 2060) can serve as display card or extra rank.
- ~24 CPU threads and 30+ GiB RAM recommended.
- There is NO GPU P2P on GM107. Do not waste time on peer-access configuration; it is a
  silicon limitation. All inter-GPU traffic is host-staged.

## 1. OS + driver

Ubuntu 26.04 was used. Steps:

```bash
# driver: 580 branch is the last one supporting Maxwell
sudo apt-get update
sudo apt-get install -y nvidia-driver-580
# CUDA toolkit: CUDA 12.4 from the Ubuntu archive (CUDA 13 dropped Maxwell)
sudo apt-get install -y nvidia-cuda-toolkit
# build tools
sudo apt-get install -y build-essential cmake ninja-build git gcc-13 g++-13
```

Notes:
- Secure Boot: either disable it in the BIOS, or enroll the DKMS MOK key at the next
  reboot (`mokutil --import /var/lib/shim-signed/mok/MOK.der`). Without this the NVIDIA
  kernel module will not load ("Key was rejected by service").
- Verify: `nvidia-smi` lists all GPUs, `nvcc --version` reports 12.4.x.

## 2. Build

The source in `src/` is llama.cpp v1.1.0 with third-party Maxwell patches applied and our
meta-backend fix (`meta-tail-fix.patch`) already applied. Build out of tree:

```bash
cmake -S src -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=50 \
  -DGGML_CUDA_GRAPHS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler
cmake --build build -j $(nproc)
```

- `CMAKE_CUDA_ARCHITECTURES=50` is for Maxwell. If another GPU generation participates
  (e.g. RTX 2060 = sm_75), use `"50;75"`.
- Use gcc-13 as host compiler (CUDA 12.4 rejects newer GCCs; the flag above also relaxes it).
- Binaries land in `build/bin/`.

## 3. Model files (not included in this repo)

Get Qwen4-35B-A3B in GGUF (Q4_K_M) plus its vision projector (mmproj) from Hugging Face
(`ggml-org/Qwen4-35B-A3B-GGUF`, Apache-2.0). Roughly 36 GB + 0.9 GB.

## 4. Run

Tensor split (fastest for single requests) across 4 M10 dies, excluding the display GPU:

```bash
GGML_CUDA_MMVQ_WIDE=1 LLAMA_QWEN4EXP_HC_FOLD=1 GGML_SCHED_SPLIT_INPUTS_CAP=1 \
GGML_CUDA_ALLREDUCE=internal \
./build/bin/llama-bench -m model.gguf \
  -ngl 99 -sm tensor -dev CUDA1/CUDA2/CUDA3/CUDA4 \
  -fa on -ub 512 -ctk q8_0 -ctv q8_0 -p 512 -n 32
```

Pitfalls that cost us hours - check them BEFORE debugging hardware:

1. `llama-bench -dev` takes SLASHES (`CUDA1/CUDA2`). Commas mean "multiple separate test
   runs", each with one device - it will silently OOM on a single die.
2. `-ts` also takes slashes in llama-bench (`3409/7302/...`); `llama-server` and
   `llama-mtmd-cli` take commas for `-dev` and `-mmdev`. Check `--help` every time.
3. `-sm row` is NOT implemented for CUDA in this version (only SYCL has split buffers).
   Use `-sm tensor` (modern meta-backend path) or `-sm layer`.
4. Tensor mode requires flash attention (`-fa on`).
5. When sending commands through `ssh` from PowerShell, embedded double quotes are
   stripped. Write the remote command into a script file and pipe it:
   `Get-Content cmd.sh | ssh host "tr -d '\r' | bash -s"`.

Server launch (router with model presets, vision on the display GPU) is in
`scripts/launch-qwen4-vision.sh`; the preset INI format is `key = value` with CLI option
names (see llama-server README "models-preset").

## 5. Optional host services (scripts/ contains all of them)

- `nvidia-power-limit.sh` + a systemd oneshot unit: cap GPU power (per-model targets,
  clamped to each card's min/max).
- `gpu-monitor.py` + systemd unit: tiny web UI (port 8090) for GPU/CPU/RAM stats.
- `mount-usb-stick.sh` + systemd unit: mount the model storage by filesystem UUID.

## 6. Verification checklist

- `./build/bin/llama-bench --list-devices` shows every GPU.
- A short tensor-mode bench produces tokens and the GPU monitor shows load on all dies.
- `journalctl -u nvidia-power-limit` shows the applied limits.

## 7. Known results (what "good" looks like)

4-die tensor, ub 512, q8_0 KV, 37 W cap: ~54 t/s pp512 and ~17 t/s tg32 sustained
(~74 / ~18 burst on the first run after idle). Generation drops as rank count grows
(8 dies: 9-13 t/s). See README.md.
