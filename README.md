# Droplet state and droplet behaviour in cold-wire GTAW — physics-informed, control-conditioned forecasting from high-speed video

**Scope (fixed 2026-11-23): measure the droplet state and forecast the droplet behaviour.** Nothing
else is in the pipeline: process-regime labels, the GP regime map, Bond/Weber numbers and the
p(unstable) output were removed from the main flow (kept, unmaintained, under `legacy/`).

```
video ──Stage I──► masks ──► y(t) ∈ R^12 per frame ──► transfer events, cycles, Q_transfer
                                   │
         u(t) = (I, H, vw, vt) ────┴──Stage III──► Physics-SSM: ŷ(t+h) quantiles, time to transfer,
              (missing values masked)               p(detach within h)   + LSTM and PINN references
```

**Data and time base.** The videos are the high-speed recordings of Supriadi (2022, Cranfield
University): recorded at **1500 frames/s**, stored as files that play back at a slower rate.
`configs/default.yaml` keeps the two apart: `video.capture_fps` is used for every computation,
`video.playback_fps` only describes the file (`00_audit.py` checks it against the container and
never overwrites `capture_fps`). Every duration in the config is in real seconds and is converted
to frames in one place (`droplet/config.py: resolve_time`):

| Config (real time) | Frames at 1500 frames/s |
|---|---|
| `model.history_s: 0.4` | 600 |
| `model.horizons_s: [0.05, 0.1, 0.2]` (+ nowcast, + one frame) | 0, 1, 75, 150, 300 |
| `model.supervised_s: 0.1`, `model.window_hop_s: 0.02` | 150, 30 |
| `model.mass_min_horizon_s: 0.02` | 30 |
| `events.refractory_s: 0.05`, `events.glare_window_s: 0.005` | 75, 8 |
| `splits.purge_s: null` → the largest horizon | 300 |

The 600-frame history is used as it is; no temporal sub-sampling (`model.stride`) was needed: one
epoch of the `--small` Physics-SSM on No 26 takes about 1.5 s on the CPU of this machine.

## External code (cloned, pinned — `scripts/fetch_third_party.sh`)

| Repo | Used for | Why |
|---|---|---|
| [alxndrTL/mamba.py](https://github.com/alxndrTL/mamba.py) @5c4136c | `MambaBlock`, `pscan`, `RMSNorm` → subclassed as `ControlMambaBlock` | Pure-PyTorch Mamba (runs on CPU; switches to the official CUDA kernel when `mamba_ssm` is installed) |
| [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) @21d7850 | `DoubleConv/Down/Up/OutConv` → `CompactUNet` (width parameter) | Reference U-Net; the default 31 M params is too large for < 500 masks |
| [facebookresearch/sam2](https://github.com/facebookresearch/sam2) (optional, `--with-sam2`) | `stage1/sam2_propagate.py` | Needs torch ≥ 2.5 + GPU; it cannot run in the reference CPU environment |

WeldMamba [11] has no public code (checked Nov 2026), so it is not used as a code base.

## Layout

```
droplet/
  io.py, config.py, materials.py      video I/O + metadata audit, per-video geometry, ρ σ μ table
  audit.py                            Phase 0 go/no-go (ROI-PCA, flash, classical area)
  stage1/ segment_classical.py        baseline (RQ1 reference)
          unet.py, annotations.py     compact U-Net, LabelMe/COCO polygons and RLE labels → masks, training
          sam2_propagate.py           SAM 2 prompt-at-tip propagation (GPU)
          calibration.py              px→mm from the wire diameter at 5 positions
          descriptors.py, events.py   mask → 12 descriptors; transfer flags, cycles, Q_transfer
          extract.py                  video → descriptor table
  stage3/ dataset.py                  0.4 s windows, multi-horizon targets, censoring, masks, physics inputs
          model.py                    Physics-SSM (+ O(1) recurrent step), LSTM and PINN references
          losses.py                   pinball + censored-L1 + BCE(detach); L_mass, L_detach
          train.py                    training, early stopping, scoring, rollouts, bootstrap CIs
  validation/ splits.py, metrics.py   cycle/video splits with purge, leave-one-level-out; Section 7 metrics
  synthetic.py                        SYNTHETIC lumped-droplet series for pipeline tests only
scripts/ 00_audit.py  export_frames.py  import_rle_labels.py  train_unet.py  01_extract.py
         table_report.py  03_train.py
legacy/  stage2/, 02_regimes.py, tests/   regimes, GP map, Bo/We — out of scope, not maintained
configs/default.yaml                  all parameters (real seconds) + per-video geometry
data/conditions.csv                   one row per video (control inputs, wire, alloy)
data/labels/*.json                    Droplet Mask Studio exports (RLE masks)
data/raw/*.mov                        3 videos: No 26 (labelled), No 27, No 31 (gitignored; sha256 35ac758a…97078c)
```

## Setup

```bash
scripts/fetch_third_party.sh
# This machine: the system Python 3.9 already has torch 2.2.2 / numpy 1.26 / OpenCV, so the venv
# reuses it and needs no extra disk space:
/usr/bin/python3 -m venv --system-site-packages .venv
# Elsewhere: python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                # 50 tests (testpaths = tests)
```

## Workflow (matches the work plan, Section 8)

```bash
V="data/raw/No 26 1500 mms 35mms.mov"
# Phase 0: metadata, calibration, go/no-go (add --manual marks.csv with a 'frame' column)
.venv/bin/python scripts/00_audit.py "$V"
# Phase 1: export ROI frames → annotate in LabelMe ('droplet', 'wire') → train U-Net (split by video)
.venv/bin/python scripts/export_frames.py "$V" --n 60 --events "outputs/audit/No 26 1500 mms 35mms/signals.csv"
.venv/bin/python scripts/train_unet.py --train <stems...> --val <stems...>
# Phase 2: descriptors (a table imported from label masks is kept unless --overwrite)
.venv/bin/python scripts/01_extract.py "$V" --method unet        # → outputs/descriptors/
.venv/bin/python scripts/table_report.py                         # transfers, rate, mm_per_px, dV/dt vs wire feed
# RQ1 reference only: classical threshold → outputs/baseline_classical/ (NOT results, see below)
.venv/bin/python scripts/01_extract.py "$V" --method classical
# Phase 3: withheld cycles / leave-one-level-out, 5 seeds, SSM vs LSTM vs PINN (--small: small network, same history)
.venv/bin/python scripts/03_train.py --protocol cycles
.venv/bin/python scripts/03_train.py --protocol lolo --param wire_feed_mm_s current_A
# descriptors still in pixels (no wire_diameter_mm at extraction) → physics is refused; data-only:
.venv/bin/python scripts/03_train.py --protocol cycles --no-physics
# No training data yet → pipeline check on SYNTHETIC data:
.venv/bin/python scripts/03_train.py --synthetic --small --epochs 8 --seeds 0
```

## Dùng nhãn từ Droplet Mask Studio

Nhãn xuất từ Droplet Mask Studio (JSON, mask dạng RLE theo hàng, ROI riêng `[715, 390, 220, 160]`)
nằm ở `data/labels/` và được đưa vào pipeline bằng đúng 3 lệnh, theo thứ tự:

```bash
python scripts/import_rle_labels.py "data/raw/No 26 1500 mms 35mms.mov" data/labels/droplet_labels_auto_v8_all.json
python scripts/train_unet.py --train "No 26 1500 mms 35mms__train" --val "No 26 1500 mms 35mms__val"
python scripts/03_train.py --protocol cycles --models ssm
```

1. `import_rle_labels.py` giải mã RLE, dời mask sang ROI của pipeline, ghi
   `data/annotations/<stem>__train` và `<stem>__val` (hai đoạn liền nhau của cùng video, cách nhau
   `--purge` khung; val chỉ gồm mask tay) và `outputs/descriptors/<stem>.csv` + `.json`
   (`method = "label_masks"`). Khung `review = true` có `valid = 0` và descriptor hình học = NaN:
   Stage III coi là thiếu ở đầu vào và không dùng làm đích dự báo.
2. `train_unet.py` in cảnh báo vì val thuộc cùng video: IoU khi đó chỉ là **trong-video**. Lớp
   `wire` không có nhãn nên không có IoU cho lớp này.
3. `03_train.py` huấn luyện Physics-SSM (L_data + L_mass + L_detach) trên bảng `label_masks` và
   ghi `outputs/stage3/cycles/ssm_seed0.json` (thêm `--small --epochs 3 --seeds 0` để chạy thử
   trên CPU; `--small` chỉ thu nhỏ mạng, không rút ngắn lịch sử).

Khi đã có checkpoint, `01_extract.py --method unet` **không** ghi đè bảng `label_masks` trừ khi có
`--overwrite`. `python scripts/table_report.py` in danh sách transfer kèm tỉ lệ diện tích sau/trước,
tần số theo giây thật, `mm_per_px`, tỉ số dV/dt đo được so với v_w·π·d_w²/4 và tỉ lệ khung pendant.

Quy ước riêng của bảng `label_masks`:

- **Giọt treo (pendant) = `valid == 1` và `area > 0`.** Mask được gán từ đầu dây đến trước khi
  chạm bể nên không cần `pool_line`; `gap_mm` để NaN và tự bị loại khỏi danh sách đích dự báo
  (`active_target_cols`). Các method khác vẫn dùng `gap_mm > 0`.
- **Transfer = diện tích tụt bền, glare không tự sinh transfer** (`events.glare_mode: confirm`,
  `events.persist_frames: 5`): trung vị 5 khung hợp lệ sau phải < 75 % trung vị 5 khung hợp lệ
  trước; glare chỉ xác nhận một lần tụt trong ±0.005 s; cờ có `q_transfer = 0` bị bỏ (số bị bỏ ghi
  ở `events` trong `<stem>.json`). Baseline classical giữ `glare_mode: or`.

- **Khung review không làm mất transfer.** Transfer được dò trên diện tích mask của mọi khung có
  nhãn, kể cả `review = true`; `valid = 0` chỉ loại khung khỏi đầu vào/đích của mô hình.
  `<stem>.json` ghi `events.transfers_in_review` (khung gắn cờ hoặc khung ngay trước nó có
  `valid = 0`) và tỉ lệ diện tích sau/trước của từng transfer.

Ba giới hạn cần nhớ:

- **Cân bằng khối lượng lệch ~59 lần với `conditions.csv` hiện tại**: No 26 có dV/dt đo được
  17–21 mm³/s giữa các transfer, còn v_w·π·d_w²/4 = 1178 mm³/s với `wire_feed_mm_s = 1500` và
  `wire_diameter_mm = 1.0` (tỉ số 0,017; `scripts/table_report.py`). L_mass vì thế đứng ở ≈ 1,0 và
  kéo ngược dữ liệu cho tới khi đơn vị của tốc độ cấp dây được kiểm lại.
- **Hiệu chuẩn mm/px còn yếu**: `mm_per_px` = 0,0364 dựa trên đường kính dây giả định 1,0 mm và
  27,5 px đo trên ảnh trung vị, phân tán 23 % giữa 5 vị trí (17,5–35 px).
- **Một video chỉ đủ kiểm tra pipeline, chưa phải kết quả**: No 26 dài 1,326 s thật và có 4
  transfer (khung 255, 513, 776, 1386). Dưới 5 chu kỳ thì test = chu kỳ cuối và val = phần cuối
  của các chu kỳ train (sau purge): 594 khung train (5 cửa sổ), 192 val, 603 test, 600 bị purge.
  Chu kỳ test không có transfer nào phía sau nên thời gian-đến-transfer có `n_events = 0`.

## Forecast on the 12 mask cycles of `final_package_droplet_dynamics` (package12)

A second, separate data source: `aligned.npz` holds the droplet masks of 12 transfer cycles
(5663 frames, 130 / 180 / 230 A) and no camera images. Only the forecast part runs on it.

```bash
python scripts/import_aligned_cycles.py /path/to/aligned.npz --config configs/package12.yaml
python scripts/03_train.py --config configs/package12.yaml --protocol cycles --models ssm lstm --no-physics
python scripts/03_train.py --config configs/package12.yaml --protocol lolo --param current_A --models ssm lstm --no-physics
```

- one table per cycle in `outputs_pk12/descriptors/` (pixels, no calibration, no frame rate: time is
  counted in frames; `gap_mm`, `plume`, `glare`, `confidence` are empty and are masked at the input and
  left out of the targets); `data/conditions_pk12.csv` is regenerated by the import script
- history 150 frames, horizons 10 / 20 / 40 frames; physics off (`--no-physics`)
- every table holds one cycle, so the split is **by table**: test = `pk12_A130_C2`, `pk12_A180_C2`,
  `pk12_A230N_C1` (held out by the package authors), val = `pk12_A180_C3`; `--test-stems` /
  `--val-stems` override. Nothing is cut inside a cycle
- every run reports, per horizon, `rmse_hold_h` (forecast y(t+h) = y(t)) and
  `skill_h = 1 - rmse_h / rmse_hold_h` in standardised units, overall and per test cycle
  (`outputs_pk12/stage3/<tag>/<model>_seed<k>.json`, `summary_*.csv`, `per_cycle_*.csv`)
- `notebooks/kaggle_package12_forecast.ipynb` runs all of it on a Kaggle GPU (`--device cuda`)

### Ablation ladder V0 – V5 (`scripts/run_ablation.py`, `notebooks/kaggle_package12_ablation.ipynb`)

Seven model options, each a `model:` key that is off by default (with all of them off the results
are those of the run before the options existed: `tests/test_stage3.py`), explained in
`droplet/stage3/features.py`: `target_mode` (delta), `targets` + `smooth_frames` (causal input,
symmetric target), `dropout` (small model), `sequence_mode` (whole-cycle training, recurrent
evaluation from frame 0), `shape_latent` (12 SDF PCA coefficients, PCA fitted on the training tables
of each split), `forecast_mode` (one-frame rollout, 10-step unroll in training), `osc_states`
(complex A in the SSM blocks). The steps are listed under `ablation:` in `configs/package12.yaml`.

```bash
python scripts/import_aligned_cycles.py aligned.npz --config configs/package12.yaml --shape-pcs 12
python scripts/run_ablation.py prep                     # CPU, once: scaler, hold, ridge per split
python scripts/run_ablation.py plan --phase cycles      # two queues balanced on estimated time
CUDA_VISIBLE_DEVICES=0 python scripts/run_ablation.py worker --phase cycles --queue 0 &
CUDA_VISIBLE_DEVICES=1 python scripts/run_ablation.py worker --phase cycles --queue 1
python scripts/run_ablation.py collect                  # metrics.csv, summary.md, trajectories.png, timing.csv
python scripts/run_ablation.py plan --phase lolo        # best SSM step, leave one current out; workers, collect
```

References: hold (y(t+h) = y(t)) and ridge (`droplet/stage3/baselines.py`: lags minus the last
frame -> delta, one model per quantity and horizon, penalty chosen on the validation cycle). The
main comparison uses only test steps with >= 150 frames seen; 20-99 and 100-149 are reported
apart, with ridge refitted on N = 20 / 100 frames.

### Learning curve of SSM V0 (`scripts/run_learning_curve.py`, `notebooks/kaggle_package12_learning_curve.ipynb`)

4 folds of 3 test cycles (`learning_curve:` in `configs/package12.yaml`); for every fold, size
k ∈ {3, 5, 7, 9} and draw r ∈ {0, 1, 2} the 9-cycle pool is shuffled once with seed 100·fold + r,
the first cycle validates and the first k cycles are the subset (nested in k; `droplet/stage3/
learning_curve.py`). Each run fits scaler + ridge (N = 150) on its own training cycles and trains
SSM V0 (config as it is, seed r). The notebook is pushed twice (`SHARD = 0`: folds 1, 2;
`SHARD = 1`: folds 3, 4), two GPU queues each, and only saves raw predictions:

```bash
python scripts/run_learning_curve.py plan --shard 0 --out shard0
CUDA_VISIBLE_DEVICES=0 python scripts/run_learning_curve.py worker --shard 0 --queue 0 --out shard0 &
CUDA_VISIBLE_DEVICES=1 python scripts/run_learning_curve.py worker --shard 0 --queue 1 --out shard0
python scripts/merge_learning_curve.py shard0 shard1    # CPU: metrics.csv, summary.md, learning_curve.png, timing.csv
```

Variant `--variant fixed` (`learning_curve.variants.fixed`, outputs in `outputs_pk12/learning_curve_fixed/`):
the same draws, but all k cycles train; SSM trains exactly `model.fixed_steps` = 800 steps (cosine
lr to 0, last weights, no early stopping; R² at steps 200/400/600/800 kept for the record only);
ridge penalty by leaving one training cycle out, grid 10^-6 .. 10^10. Merge with
`merge_learning_curve.py --variant fixed shard0 shard1 --compare outputs_pk12/learning_curve/metrics.csv`.

## Phase 0 results (No 26; heuristic first look, not the transfer detector)

| Check | Result |
|---|---|
| Container | 1370×756, H.264, 1992 frames declared, **1989 decoded**; playback rate matches `video.playback_fps` |
| Real duration | 1989 frames / 1500 frames/s = **1.326 s** |
| Colour | stored as RGB but monochrome (channel difference ≈ 1e-4) |
| Wire diameter in px | 27.5 px (median of 5 positions), **spread 23 %** (17.5–35 px) → calibration needs a manual check or a reference target |
| ROI-PCA drops | 35 events, median interval 38.5 frames |
| Arc flashes | 13; 9/13 fall on a PC1 drop within ±5 frames |
| Label-mask transfers (the detector that counts) | **4** (frames 255, 513, 776, 1386) = 3.0 per second; 3 of them lie in review stretches |

The ROI-PCA heuristic of the audit over-detects by an order of magnitude compared with the label
masks: most of its "events" are flashes or surface motion without loss of droplet area. Use it
only to see whether a new video has any cycle structure; transfer flags come from
`droplet/stage1/events.py` on a descriptor table.

## Guards against using invalid data

- **Classical-baseline tables are quarantined.** On the test video the threshold mask swallows
  the pool, the wire shadow and reflections (area 145–9 700 px², 42 "transfers" that are mostly
  mask break-ups), so its descriptors are not measurements. `01_extract.py --method classical`
  writes to `outputs/baseline_classical/` (with a `NOT_RESULTS.txt`); `03_train.py` never reads
  it and also rejects any table whose sidecar JSON says `method: classical`. The tables that are
  in that folder today were made before the time base was corrected (their `t_s` is wrong).
- **No physics on pixels.** Without `wire_diameter_mm` the `*_mm` columns hold pixels (sidecar
  JSON: `mm_per_px: NaN`, `units: px`). `train_model` raises if physics is on and any video
  lacks a finite `mm_per_px`, feed rate, wire diameter or material constants
  (`check_physics_inputs`). Use `--no-physics` until the calibration exists.
- **Pendant frames only.** Label-mask tables: a valid mask with area > 0. Segmenter tables:
  `gap_mm > 0`; an unknown gap (no `pool_line`) is *not* pendant (`pendant_if_gap_unknown: false`)
  and both physics terms are then masked out, with a warning.
- **Missing control inputs are masked.** Each control enters the model as (standardised value,
  available flag); an empty cell in `data/conditions.csv` gives (0, 0), never "0 A".

### No 27 and No 31 (Phase 0 only; tip checked on `outputs/audit/<stem>/preview_roi_x3.png`)

| | No 27, 0.0 mm from melt pool | No 31, 4 mm from melt pool |
|---|---|---|
| Frames / real duration | 1132 / 0.755 s | 2256 / 1.504 s |
| Wire tip (full-frame px) | (870, 445) | (862, 455) |
| Wire diameter in px | 7.5, spread 51 % → **not usable** | 28.5, spread 28 % |
| PC1 drops (heuristic) | 2 | 54 |
| Arc flashes | 0 | 11 |
| Reading | wire in the pool: continuous liquid bridge, no droplet cycle | free droplet |

No masks or descriptor tables exist for these two videos yet.

## Deviations from the brief (each tested or argued in code comments)

1. **Mass loss only at horizons ≥ 0.02 s** (`mass_min_horizon_s`, 30 frames). The wire volume fed
   in one frame is far smaller than the volume measurement noise (3 % area error ≈ 4.5 % volume
   error), so the brief's per-frame dV/dt residual would fit noise.
2. **Mass and detachment losses are masked to pendant frames.** While a liquid bridge drains into
   the pool, V̇ = vw·πd²/4 − Q_transfer does not hold.
3. **Tate balance: main physics risk.** With plausible numbers (steel, d_w = 1.2 mm, droplet
   ≈ 3–4 d_w): Bo ≈ 0.5–0.7, ρgV ≈ 2 mN < π·w_neck·σ ≈ 6 mN. Tate then predicts *no*
   gravitational detachment, yet transfer is observed, here by contact with the pool. The hinge
   would push p_det → 0 against the data. Check κ (or make it learnable) once the calibration is
   trusted.
4. **Detachment hinge only for the next frame** (`detach_max_horizon_frames: 1`). The force
   balance is evaluated at τ; a droplet that is too light now can detach later after growing, so
   the hinge is not applied to p_det at the 75 / 150 / 300-frame horizons.
5. **One volume definition.** L_mass and L_detach use the predicted `volume_mm3` (solid of
   revolution about the wire axis), not πd_eq³/6 from the projected area.
6. **The nowcast state is a stop-gradient anchor in both physics terms.** Otherwise the
   optimiser lowers the hinge by distorting the nowcast neck/volume instead of p_det: on
   synthetic data the SSM nowcast nRMSE went 0.21 → 2.1 (neck_mm alone 0.17 → 14) with physics
   on. With the anchor it is 0.20 (`test_physics_losses_leave_the_nowcast_alone`,
   `test_copy_input_nowcast`).
7. **Forecast targets = physical state only** (`TARGET_COLS`). `transfer`, `plume`,
   `confidence`, `glare` are inputs, not quantile targets; rollouts feed them back as missing.
8. **Extra descriptor `glare`** = saturated-pixel fraction around the tip. The tip region is
   already near saturation (p99.5 ≈ 246/255), so intensity percentiles miss the flash, but the
   saturated *area* jumps at the flash. It can confirm an area drop but never creates a transfer.
9. **Splits**: contiguous cycle blocks with a purge gap equal to the largest horizon (300
   frames), so no target y(τ+h) crosses a split boundary. With fewer than 5 cycles validation is
   the tail of the training cycles instead of being empty; an empty validation split is reported
   (`val_empty: true`, checkpoint then selected on the training loss). `random_cycles` is available.
10. **PINN reference context = 30 frames** (0.02 s), hard-wired in `PINNMLP`; it was not rescaled
   with the time base.

## Compute (this machine: Intel i5-8257U CPU, no GPU)

| | |
|---|---|
| Physics-SSM | 0.50 M params (brief ≈ 0.6 M) |
| Recurrent step | 5.3 ms/frame (O(1); matches the parallel scan to 1e-4) — far from the 0.67 ms frame period, so this is offline analysis |
| `--small` Physics-SSM, 600-frame history, No 26 | 22 training windows, ≈ 1.5 s per epoch |
| Compact U-Net 256² | 49 ms (base 8) / 83 ms (base 16) per frame on CPU |
| Training, full model | measured before the time-base change at 4.5 s/step (batch 16, 180-frame windows); 600-frame windows are ~3× that → **train on a GPU** |

## Inputs still needed

- `data/conditions.csv`: the No 26 row holds the values given on 2026-12-01 (feed 1500, travel
  1.5 after Table 1 of Supriadi 2022; wire diameter 1.0 mm and stainless_304 are assumptions).
  The unit of the wire feed needs checking (see the mass balance above); No 27 / No 31 rows are
  still empty; `current_A`, `wire_height_mm` are optional and masked while empty.
- A calibration that does not rest on the 23 %-spread wire-width measurement.
- Masks for No 27 and No 31, and hand-marked transfer instants to check the detector.
