# INERTNET v2

Implementation of [PREREG.md](PREREG.md). Steps are listed in [PLAN.md](PLAN.md).

## Setup

On a new pod (network volume at /workspace with the dataset and the backup):

```bash
git clone https://github.com/gyubak/inertnet /root/inertnet && cd /root/inertnet && bash scripts/pod_setup.sh
```

Manual steps:

```bash
pip install -r requirements.txt && pip install --no-deps -e .
# pod only (PLAN 3): fused Mamba kernels (prebuilt for torch 2.8 / CUDA 12 / cp312).
# Install WITHOUT dependencies: mamba-ssm >= 2.3 requires triton >= 3.5 and pip then
# replaces torch 2.8 (and overwrites its CUDA 12 cuDNN/NCCL libraries).
pip install --no-deps https://github.com/state-spaces/mamba/releases/download/v2.2.5/mamba_ssm-2.2.5+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install --no-deps https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install "transformers==4.46.3"   # imported by mamba_ssm/__init__; 5.x removed GreedySearchDecoderOnlyOutput
# Without these the pure-PyTorch reference Mamba is used.
```

Data: WOMD v1.3.1 `uncompressed/scenario` TFRecord shards. On the pod the splits are
`/root/dataset/womd/splits/{train,dev,test}` (symlinks: training 00000–00089, training
00090–00094, validation 00010–00019). They are parsed on the
fly (about 20 ms per scene), so no preprocessing step is needed. On first use an
offset index (`*.offidx.json`) is written to `--index-cache`.

## Layout

| PREREG | Code |
| --- | --- |
| 4.3 slots, scene frame; 4.4 map segments, selection, signals | `src/inertnet/data/process.py` |
| 5.2 training occlusion; 5.3 P2 occlusion | `src/inertnet/data/occlusion.py` |
| scenario parser (no TensorFlow) | `src/inertnet/data/{womd_pb,tfrecord,scenario}.py` |
| batches, rotation augmentation | `src/inertnet/data/dataset.py` |
| 4.1, 4.2 model | `src/inertnet/model/inertnet.py`, `src/inertnet/model/encoders.py` |
| 6 losses; schedule, bf16, compile, accumulation | `src/inertnet/train/losses.py`, `src/inertnet/train/trainer.py` |
| 7.1–7.4 metrics, CV baseline, trajectory types; 9.1 gates; 9.3 | `src/inertnet/eval/{metrics,evaluate}.py` |
| 7.5, 8 aggregation, bootstrap, verdict | `src/inertnet/eval/judge.py` |

## Commands

```bash
# 4.3 slot count and 7.4 per-split trajectory-type shares
python scripts/dataset_stats.py --split train=DIR --split dev=DIR --split test=DIR --out stats.json

# PLAN 3: grad-clip threshold (PREREG 13): both models once without clipping, then
python -m inertnet.train.trainer --model gru --train TRAIN_DIR --grad-clip 0 --log-every 1 \
    --steps 1000 --warmup 200 --lr 2e-4 --seed 0 --out runs/clipmeasure_gru      # same for mamba
python scripts/grad_clip_from_logs.py runs/clipmeasure_gru runs/clipmeasure_mamba

# training (pilot example: PREREG 6); --grad-clip is required
python -m inertnet.train.trainer --model mamba --train TRAIN_DIR --dev DEV_DIR --grad-clip CLIP \
    --steps 2000 --warmup 200 --lr 2e-4 --seed 0 --out runs/pilot_mamba_lr2e-4_s0
#   memory rules (6): --checkpoint-layers ; --batch 4 --accum 2 ; --batch 4 --accum 4
#   an interrupted run resumes from <out>/last.pt with the same command

# evaluation (P1, P2, gates; --frame-modes even even_dt2 odd_missing for 9.3)
python -m inertnet.eval.evaluate --ckpt runs/X/last.pt --data DIR --out runs/X/eval_dev
python -m inertnet.eval.evaluate --data DIR --out runs/cv_only          # CV baseline only

# PLAN 5: the single test-set evaluation (guards: both main runs finished, not run before,
# pre-test commits pushed) -> runs/test/{gru,mamba}, runs/test/judgement.json
python scripts/run_test.py

# 8.2 verdict (run_test.py calls this)
python scripts/collect_seed_metrics.py --mamba D0 D1 D2 --gru D0 D1 D2 --out seed_metrics.json
python -m inertnet.eval.judge --mamba runs/main_mamba/test --gru runs/main_gru/test \
    --seed-metrics seed_metrics.json --out judgement.json
```

## Tests

```bash
pytest -q                          # data tests use INERTNET_DATA (default /root/dataset/womd/splits/train)
pytest -q -m "not cuda"            # skip the GPU compile test
```

The six PLAN 2 tests are:

| PLAN test | Test |
| --- | --- |
| future leak | `test_model.py::test_future_leak_model_is_causal`, `::test_future_leak_p1_pipeline` |
| occlusion leak | `test_model.py::test_occlusion_leak_training`, `::test_occlusion_leak_p2` |
| CV baseline uses visible input only | `test_eval.py::test_cv_baseline_uses_only_visible_input`, `::test_cv_in_pipeline_ignores_hidden_and_future` |
| cell GRU equals nn.GRU | `test_model.py::test_gru_cell_matches_nn_gru` |
| detach | `test_model.py::test_traj_loss_does_not_reach_gt_head` |
| map selection ignores t≥11 | `test_data.py::test_map_selection_ignores_future` |

With mamba-ssm installed, `test_model.py::test_mamba_reference_matches_mamba_ssm` also compares the reference Mamba with the fused kernels.
