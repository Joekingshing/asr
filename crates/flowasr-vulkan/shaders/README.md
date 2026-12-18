# FlowASR Vulkan 1.3 Compute Shaders

All `.comp` GLSL sources in this directory are precompiled to SPIR-V (`spv/*.spv`) and embedded into the `flowasr-vulkan` crate via `include_bytes!`, so builds and runtime have **zero** Vulkan SDK or `glslc` dependency.

## Recompiling shaders during development

```bash
for f in crates/flowasr-vulkan/shaders/*.comp; do
  base=$(basename "$f" .comp)
  glslangValidator -V --target-env vulkan1.3 "$f" -o "crates/flowasr-vulkan/shaders/spv/${base}.spv"
done
```
