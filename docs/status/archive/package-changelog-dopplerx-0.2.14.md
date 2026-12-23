# DopplerX 0.2.14 changelog

Moved out of the runtime archive. Current notes are in the root `CHANGELOG.md`.

## DopplerX 0.2.14 (2026-12-09)

- Qwen4-35B-A3B decode: subgroup dual-nibble Q4 MoE route, structural
  bind-group cache and HC PreparedDecodeWorkspace reuse, F16 HC decode
  projections, and layer-ahead submit (Jupiter quiet host: 10.31 to 17.69
  decode tok/s, exact 32-token greedy parity).
- Node WebGPU defaults enable `vulkan_enable_f16_on_nvidia`, so Dawn exposes
  `shader-f16` on NVIDIA Vulkan drivers older than 615.71 (Jetson Orin 540.4)
  instead of widening every f16 path to f32. `probeShaderF16` still disables
  f16 when a compile fails.
