# LIDAR_Point_PointNet2

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI_5k object point clouds |
| Verdict | **pass** - converged, above chance |
| Metric | val accuracy = **0.9912** (reference: chance / trivial baseline = 0.813) |
| Training loss, first 10 % → last 10 % | 0.42071 → 0.04382 |
| Compute | 0.015 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 3/4 pass |

![training loss](results/curve.png)

## Notes

chance = majority-class rate of the val split; train 17487 / val 8741 objects; steps 4000

## Method and Workshop deviations

See the docstring at the top of `code/points.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/points.py --model pointnet2
python - <<'EOF'
import json; print(json.load(open("runs/pts_pointnet2/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
