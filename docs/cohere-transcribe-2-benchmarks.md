# Cohere Transcribe 2.0 Benchmarks & Recipe Proposal

Measured **2026-12-08** on Omarchy Linux across three machines using the exact same `10.02 s` (`160,320` sample, 16 kHz mono) FLEURS Arabic (`64` tokens) and English (`42` tokens) clips.

All unquantized and asymmetric 4-bit decoder runs below passed **100% exact greedy token parity** against the PyTorch BF16 oracle (`64/64` AR, `42/42` EN, `0` word edits, `0` NaNs).

## Cross-Platform Scoreboard (`batch = 1`, warm median)

| Platform & Engine | Nano Arabic | Nano English | 2B Arabic | 2B English | Peak VRAM / RSS | Thermals |
|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090 (32 GB, CUDA 13.4, driver 615.78.08)** | | | | | | |
| PyTorch CUDA BF16 eager | `85.8×` (`116.8 ms`) | `129.9×` (`77.2 ms`) | `50.9×` (`196.9 ms`) | `75.0×` (`133.6 ms`) | `1.8 / 5.3 GiB` | `34–37 °C` |
| PyTorch CUDA compiled + static dec | `248.5×` (`40.3 ms`) | `328.1×` (`30.5 ms`) | `138.2×` (`72.5 ms`) | `184.2×` (`54.4 ms`) | `1.9 / 5.4 GiB` | `36–39 °C` |
| `transcribe.cpp 0.6.0` CUDA BF16 | `511.3×` (`19.6 ms`) | `696.2×` (`14.4 ms`) | — | — | `1.6 GiB` | `36–38 °C` |
| `transcribe.cpp 0.6.0` CUDA `Q4_K_M` | `460.7×` (`21.8 ms`) | `599.0×` (`16.7 ms`) | — | — | `1.1 GiB` | `36–37 °C` |
| `transcribe.cpp 0.6.0` CUDA `Q8_0` | `471.3×` (`21.3 ms`) | `601.9×` (`16.7 ms`) | — | — | `1.2 GiB` | `36–37 °C` |
| Native CUDA BF16 Graph (`sm_120`) | `375.9×` (`26.7 ms`) | `535.0×` (`18.7 ms`) | `190.2×` (`52.7 ms`) | `266.4×` (`37.6 ms`) | `1.7 / 5.2 GiB` | `38–41 °C` |
| Native CUDA `Q4_0` Graph (`sm_120`) | **`551.3×` (`18.2 ms`)** | **`741.7×` (`13.5 ms`)** | **`227.5×` (`44.0 ms`)** | **`313.7×` (`31.9 ms`)** | `1.7 / 5.1 GiB` | `38–40 °C` |
| Native CUDA 8-Layer Forced Align | **`2,066×` (`4.85 ms`)** | **`2,075×` (`4.83 ms`)** | **`1,701×` (`5.89 ms`)** | **`1,854×` (`5.40 ms`)** | `1.0 / 1.3 GiB` | `37–39 °C` |
| Hybrid 5090 + 9950X (ASR + CTC, 10-clip) | `366.6×` sustained | `526.7×` sustained | `186.4×` sustained | `262.4×` sustained | `1.7 / 5.2 GiB` | `39–42 °C` |
| **AMD Ryzen 9 9950X (16 Zen 5 cores, AVX-512)** | | | | | | |
| `transcribe.cpp 0.6.0` CPU BF16 | `12.2×` (`823.7 ms`) | `16.4×` (`609.7 ms`) | — | — | `2.7 GiB` RSS | `67–73 °C` |
| `transcribe.cpp 0.6.0` CPU `Q4_K_M` | `33.9×` (`295.2 ms`) | `43.7×` (`229.2 ms`) | — | — | `0.38 GiB` RSS | `67 °C` |
| PyTorch CPU BF16 | `28.7×` (`348.7 ms`) | `40.3×` (`248.4 ms`) | `12.7×` (`788.2 ms`) | `15.9×` (`629.8 ms`) | `1.9 / 5.3 GiB` | `67–69 °C` |
| Native Zen 5 AVX-512 BF16 (16P) | `52.2×` (`191.8 ms`) | `66.6×` (`150.5 ms`) | `17.1×` (`584.6 ms`) | `20.7×` (`484.9 ms`) | `0.9 / 4.1 GiB` | `75–76 °C` |
| Native Zen 5 AVX-512 `Q4_0` (16P) | **`107.2×` (`93.5 ms`)** | **`115.3×` (`86.9 ms`)** | **`25.0×` (`400.5 ms`)** | **`27.2×` (`367.9 ms`)** | `0.9 / 4.2 GiB` | `70–74 °C` |
| **Snapdragon X2 Elite (`SC8480XP`, Omarchy Linux)** | | | | | | |
| PyTorch CPU BF16 (12 Prime cores) | `7.4×` (`1,358 ms`) | `9.4×` (`1,064 ms`) | — | — | `1.45 GiB` RSS | — |
| Hex 3.7.0 Native (Adreno X2-90 Vulkan) | `27.1×` (`370 ms`) | — | — | — | — | — |
| X2 Elite NPU Lossless BF16 + FP16 | `65.7×` (`152.6 ms`) | `89.3×` (`112.2 ms`) | `23.1×` (`434.6 ms`) | — | `689 MiB` RSS | `59.0 °C` DSP |
| X2 Elite NPU FP16 Enc + `Q4_0` Dec | **`137.1×` (`73.1 ms`)** | **`135.6×` (`73.9 ms`)** | **`31.3×` (`319.8 ms`)** | **`35.4×` (`283.3 ms`)** | `708 MiB` arena | `59.0 °C` DSP |
| X2 Elite NPU 8-Layer Forced Align | **`404.4×` (`24.8 ms`)** | **`439.0×` (`22.8 ms`)** | **`239.2×` (`41.9 ms`)** | **`216.7×` (`46.2 ms`)** | — | `59.0 °C` DSP |

## Engineering Notes for `omarchy-local-ai`

1. **Outlier-aware precision (`fp8_scales.safetensors`):** Layers 12, 13, and 19–23 `ff.down_proj` have activation spikes up to `2,954×` the median (`4.35`). Keep the Conformer encoder in FP16/BF16 (as `transcribe.cpp` CUDA BF16 and our asymmetric BF16-encoder + Q4-decoder paths do).
2. **Zen 5 SMT contention:** On AMD Ryzen 9 9950X, running 32 SMT threads was **`2.5×` slower** than pinning to 16 physical cores (`480.8 ms` vs `191.8 ms`). Always pin CPU ASR workers to physical cores (`0–15`).
3. **Container image:** `images/transcribe-cuda-x86/Containerfile` pins `handy-computer/transcribe.cpp` at `v0.6.0` (`fcdf11ce393741db1bf7a84c9d3b6d74c6684866`) with CUDA `86-real;89-real;120`. Once published to GHCR, a matching `runtimes/transcribe-cuda-x86.toml`, `reviews/transcribe-cuda-x86-<digest>.toml`, and `recipes/cohere-transcribe-2-nano-transcribe-cuda-x86.toml` can be enabled using `handy-computer/cohere-transcribe-2.0-nano-gguf` (`BF16` / `Q4_K_M`).

Full engineering write-up & interactive audio benchmark: https://kareemai.com/blog/snapdragon-x2-cohere-transcribe-2-lossless.html
