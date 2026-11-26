# Model checkpoint

Model weights are deliberately not stored in this repository.

Place the released PL Stage-1 checkpoint here as:

```text
checkpoints/oriscore_stage1_step7500.pt
```

Expected metadata:

- architecture: `interface_cross_symmetric_v2`
- global step: `7500`
- training seed: `329`
- preferred inference weights: EMA
- SHA256: `8d42a4aae2685614b500558ffb2a2e9b0fe5d7229ec4557b1911850f0ed41993`

Verify it with:

```bash
sha256sum checkpoints/oriscore_stage1_step7500.pt
```
