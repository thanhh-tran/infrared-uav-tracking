# Jean-Zay inference-speed summary

- Date: 2026-11-27
- Hardware: one NVIDIA H100 80GB HBM3 per array task
- Input size: 1280
- Dataset: the same 10-video Track-2 sample for every variant
- Frames per variant: 14,270
- Execution: two shards per variant, five videos per shard

Each source log reports:

```text
Processed N tracked frame(s) in T seconds (F FPS).
```

The reported aggregate is the frame-weighted micro throughput:

```text
micro_fps = sum(frames) / sum(timed_seconds)
ms_per_frame = 1000 * sum(timed_seconds) / sum(frames)
```

The timed region is the end-to-end `infer.py` tracking loop. It includes image
decoding, detector inference, tracking, drawing, and MP4 encoding. It excludes
Slurm queue time, Python/model startup before the loop, and copying final
artifacts from job scratch to persistent storage. Do not interpret the sum of
the two shard times as wall-clock completion time because the shards ran in
parallel.

Original Jean-Zay logs:

```text
baseline_botsort: logs/five-infer-870308_[01].out
ir_botsort:       logs/five-infer-870309_[01].out
ir_tracktrack:    logs/five-infer-870310_[01].out
aa_botsort:       logs/five-infer-870311_[01].out
aa_tracktrack:    logs/five-infer-870313_[01].out
```
