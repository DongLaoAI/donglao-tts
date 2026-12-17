**English** | [Tiếng Việt](vi/TRAINING.md)

# Training

Both recipes in `configs/train/` are those of the released checkpoints. Re-running a command resumes from the latest checkpoint.

```bash
donglaotts train configs/train/teacher.yaml                        # 1 GPU
torchrun --nproc-per-node 4 -m donglaotts.training.train configs/train/teacher.yaml   # several GPUs
donglaotts train configs/train/student.yaml                        # after the teacher
```

| | teacher | student |
|---|---|---|
| layers / d_model / params | 24 / 512 / 85.2M | 6 / 512 / 28.6M |
| steps | 400k | 200k |
| batch | 16 × 4 accumulation × GPUs | same |
| objective | LSD flow loss + EOS BCE, 20% text/voice dropout (for CFG) | regress the teacher's guided output (CFG 2.0 baked in); flow and EOS heads copied and frozen |
| lr | 2e-4 (Muon + AdamW), cosine, EMA 0.999 | 4e-4, EMA 0.9999 |

- Memory: batch 16 with `grad_accum_steps: 4` fits one 24–32 GB GPU. On a smaller GPU lower `batch_size` and raise `grad_accum_steps` to keep 64 rows.
- Quality "lifts off" around 150–200k teacher steps with the cosine schedule: shortening `max_steps` does not give the same model.
- The student starts from the teacher's bottom and top layers (`distill_teacher_weights` accepts an exported `model.safetensors` or a `runs/teacher/checkpoint_*.pt`; EMA is used).
- `run_dir` receives checkpoints, logs and listening samples (`sample_freq`); validation loss is logged every `valid_freq`.
- Fine-tuning: the teacher recipe trains from scratch (v1 has no option to initialise the teacher from released weights). The student can be warm-started from existing weights with `student_init_from`. Treat fine-tuning as untested and validate on your data.
- Export: `donglaotts export --teacher runs/teacher/checkpoint_00400000.pt --student runs/student/checkpoint_00200000.pt --out weights/mine`.

Smoke test before a long run: copy a config, set `max_steps: 20`, `compile: false`, and `model_overrides` with fewer layers.
