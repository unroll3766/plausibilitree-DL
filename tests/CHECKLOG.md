# CHECKLOG — plausibilitree-DL

Unique verification runs; check `$?` discipline. Date: 2026-11-23.

- 2026-11-23 — Static sanity: `conda run -n ssf python check.py` → exit 0
  (10 files compiled, all `plausdl` modules import OK).
- 2026-11-23 — Test suite: `conda run -n ssf python tests/run_all.py` → exit 0,
  15 passed / 0 failed. Covers: neg1_1/zero_1/none normalization (incl.
  zero-extent axis and affine invertibility), voxel downsample vs hand-computed
  PDAL mode=center semantics (first point per voxel, coords -> voxel center,
  incl. negative coords), FPS count/determinism/no-op, drop-before-pad ordering,
  pad jitter bounds, config validation (MIN_POINTS_DROP > MIN_POINTS_PAD error,
  voxel/fps required params), label extraction + PLOT_AREA normalization,
  end-to-end run on a synthetic 2-plot folder (ok/dropped/failed statuses,
  exit 3, resume skip), source=auto fallback, and integration against
  ../plausibilitree/examples/plot_demo (26988 -> 57 points at voxel 0.5).
- 2026-11-23 — CLI end-to-end: `conda run -n ssf python prepare.py
  ../plausibilitree/examples/plot_demo -o tests/_tmp/cli_demo --normalize zero_1
  --subsample fps --n-fps 512 --min-points-pad 512 --normalize-labels-by-area
  --include-chm --seed 1` → exit 0; labels/plot_demo.json shows values divided
  by PLOT_AREA (NUM_TREES 4 -> 0.0056588...), manifest.json summary 1 ok.
- 2026-11-23 — Audit pass vs notes.md. Fixes: --stop-on-error now exits 2
  (was 3); empty source cloud is "dropped" not "failed"; feature meta stores
  the source cloud path relative to the plot dir (portable); check.py also
  compiles tests/. Added tests t_stop_on_error_exit_code, t_empty_cloud_dropped.
- 2026-11-23 — Voxel downsample re-verified against real PDAL (env `pdal`,
  PDAL 3.5.5): `conda run -n pdal python tests/_tmp/pdal_crosscheck.py` on
  31988 points (plot_demo understory + 5000 synthetic, incl. negative coords),
  cell 0.5 → EXACT MATCH, 10981 voxels, centers + carried dims identical.
  Probing showed PDAL anchors the voxel grid at the FIRST point read
  (not origin/header offset), id = floor((p-a)/cell + 0.5), center = a+id*cell;
  subsample.py now implements exactly that (earlier origin-anchored grid was
  wrong — 10922 vs 10981 voxels on the same cloud). Note: PDAL's readers.text
  needs "skip": 1 to drop the file header or it parses it as a (0,0,0) point.
- 2026-11-23 — Re-run after fixes: check.py exit 0 (28 files);
  tests/run_all.py 17/17 exit 0; CLI voxel run on plot_demo exit 0
  (26988 -> 72 points at res 0.5).
- 2026-11-23 — Owner decision: origin-anchored voxel grid (voxelization must
  be identical across any point cloud; PDAL's first-point anchor rejected).
  subsample.py now uses id = floor(p/res + 0.5), center = id*res (origin
  anchor). New test t_voxel_order_invariant proves centers/count are identical
  under input permutations; t_voxel_origin_anchored covers tie/dup semantics.
  check.py exit 0 (11 files; _tmp scratch excluded); tests/run_all.py 18/18
  exit 0; CLI voxel run on plot_demo exit 0 (26988 -> 78 points at res 0.5).
  PDAL crosscheck (tests/_tmp/pdal_crosscheck.py) now differs from PDAL by
  design (PDAL anchors at first point); kept only as a scratch reference.
- 2026-11-23 — notebooks/train_pointnet.ipynb generated (tests/_tmp/gen_nb.py)
  and validated (tests/_tmp/validate_nb.py): nbformat 4.5, 7 cells, all 6
  code cells compile, knobs present (DEVICE_CHOICE cpu/mps/cuda/auto,
  FEATURES_DIR/LABELS_DIR/LABEL_KEY). NOT executed end-to-end: no torch on
  this box (checked ssf/NeedLR/pdal/raster_diagrams/base). The data contract
  (npz `points` + json `labels[<key>]`) is covered by tests/run_all.py.
- 2026-11-23 — Notebook audit pass (user asked to check work): read all 7
  cells, found 3 real bugs and fixed them — train loader now uses
  drop_last (a final 1-sample batch crashes BatchNorm1d in train mode);
  label std guards n==1 (NaN) and zero-std; PlotDataset validates LABEL_KEY
  at construction with the available keys listed. Also train loss now
  divides by seen samples (drop_last). Regenerated via tests/_tmp/gen_nb.py,
  revalidated (6 code cells compile, fix markers present), check.py exit 0,
  tests/run_all.py 18/18 exit 0. Still not executed end-to-end (no torch).
- 2026-11-23 — Notebook: added a descriptive-stats cell for the chosen label
  (n, mean, std, min, max over ALL plots + optional matplotlib histogram),
  placed right after the dataset cell. Regenerated + revalidated: nbformat
  4.5, 8 cells, 7 code cells compile, stats markers present
  (tests/_tmp/validate_nb.py). check.py exit 0, tests/run_all.py 18/18 exit 0.
  Still not executed end-to-end (no torch on this box).
- 2026-11-23 — User-reported bug fixed: eval cell re-scaled the TRUE labels
  (y.numpy()*y_std+y_mean) although dataset labels are already in original
  units — NUM_TREES max 655 plotted up to ~50k. Now trues.append(y.numpy());
  preds still un-standardized. Validator asserts the wrong pattern is gone.
  Regenerated + revalidated (8 cells, 7 compile, fix marker present),
  check.py exit 0, tests/run_all.py 18/18 exit 0.
- 2026-11-23 — Notebook: EXTRA_DIMS knob — user picks which per-point channels
  from the .npz to train on (e.g. ["semantic_code"]); they are stacked onto
  xyz and PointNetReg takes in_channels = 3 + len(EXTRA_DIMS). Config cell
  prints available npz arrays + label keys; dataset validates EXTRA_DIMS /
  LABEL_KEY against the first files. Validated structurally (8 cells, 7 code
  cells compile, markers present). Numpy-only contract check against a real
  prepare.py output (tests/_tmp/nb_contract.py): npz arrays = points +
  classification, tree_id, shrub_id, semantic_code, branch_code, branch_id,
  height_above_ground + meta; points+semantic_code stack to (N, 4); label
  pairing by shared name OK. check.py exit 0, tests 18/18.
- 2026-11-23 — notebooks/autoencoder.ipynb added (tests/_tmp/gen_ae.py):
  PointNet-style autoencoder, unsupervised (features only). Knobs:
  DEVICE_CHOICE (cpu/mps/cuda/auto), FEATURES_DIR, EXTRA_DIMS, N_POINTS,
  N_SAMPLES (int or "all"; 1 = load one plot and overfit it — the train loop
  repeats a lone batch to BATCH_SIZE so BatchNorm1d doesn't crash at B=1),
  LATENT_DIM, BATCH_SIZE, EPOCHS, LR, SEED. Eval cell prints recon MSE of the
  first sample + optional original-vs-reconstructed scatter. Validated
  structurally (nbformat 4.5, 7 cells, 6 code cells compile, 16 markers) via
  tests/_tmp/validate_nb.py, which now checks BOTH notebooks. check.py exit 0,
  tests/run_all.py 18/18 exit 0. Not executed end-to-end (no torch on box).
- 2026-11-23 — User asked to double-check the autoencoder's final sample plot
  (same bug as the regression eval cell, or model fit?). Verdict: NOT the
  scaling bug — the AE notebook has no label standardization; both scatter
  series come from the same (C, N) model space (slicing contract verified
  numpy-only vs a real prepare.py output, tests/_tmp/ae_eval_shapes.py:
  batch (1,4,1024), scatter slice (2,1024), range [-0.9978, 1] at neg1_1).
  Added an input-value-range print to the eval cell as a sanity check.
  Regenerated + revalidated (17 markers), check.py exit 0, tests 18/18.
- 2026-11-23 — Autoencoder LOSS knob added: "mse" | "l1" | "huber" |
  "chamfer" (symmetric xyz Chamfer via torch.cdist; O(N_POINTS^2) memory
  noted in a comment). Train loop prints the objective plus MSE every 5
  epochs; eval prints both. Chamfer formula verified in numpy
  (tests/_tmp/chamfer_check.py): self=0, symmetric, single-point case exact.
  Notebooks revalidated (22 AE markers), check.py exit 0, tests 18/18.
- 2026-11-23 — Autoencoder eval cell now plots original vs reconstructed points
  in all three projections (x-y, x-z, y-z) as a 1x3 subplot row instead of
  x-y only. Regenerated + revalidated (26 AE markers incl. the three plane
  pairs), check.py exit 0, tests 18/18.
- 2026-11-23 — Autoencoder OUTPUT_RANGE knob: decoder xyz output bounded via
  tanh (neg1_1, [-1,1]) or sigmoid (zero_1, [0,1]), "none" = linear; extra
  dims unbounded. Eval cell also prints the recon xyz range. Bound logic
  verified in numpy (tests/_tmp/bound_check.py): xyz within range, extra dims
  bit-identical. Regenerated + revalidated (31 AE markers), check.py exit 0,
  tests 18/18.
- 2026-11-24 — Optional early stopping added to BOTH notebooks: PATIENCE
  (None = off) and MIN_DELTA knobs in the config cell, train loops monitor the
  val loss, track best_val, restore the best checkpoint via load_state_dict
  after the loop, and print an early-stopping message. Both notebooks split a
  validation set via random_split with VAL_FRAC (0.2); with a single sample
  there is no val split and early stopping prints an "inactive" note.
  Notebooks regenerated from tests/_tmp generators and structurally validated
  (nbformat 4.5, all code cells compile, 29 PointNet + 39 AE markers),
  check.py exit 0, tests 18/18. NOT executed - no torch on this box.
- 2026-11-24 — Autoencoder ARCH knob: "pointnet" (existing) or "pointnet++".
  PointNet++ = two SetAbstraction levels (FPS + ball query + point MLP +
  group max) -> global max -> FC latent -> FC decoder -> two
  FeaturePropagation levels (3-NN inverse-distance interp + skip concat) ->
  per-point head; OUTPUT_RANGE bound applies to both archs via bound_xyz.
  Knobs SA_POINTS/SA_RADII/SA_NSAMPLE; guard: max(SA_POINTS) <= N_POINTS.
  Shapes + FPS/ball-query/interp math verified with a numpy mirror
  (tests/_tmp/pp_shapes.py): SA (B,128,512)->(B,256,128), FP->(B,C,N);
  caught and fixed a torch.gather ndim mismatch in index_points (3-D points
  vs 4-D grouped index). Regenerated + revalidated (56 AE markers), check.py
  exit 0, tests 18/18. NOT executed - no torch on this box.
- 2026-11-24 — Deep re-verification of the PointNet++ notebook (a6099a1) after
  user asked to check the work. tests/_tmp/pp_shapes.py now mirrors every model
  cell function in numpy and asserts: index_points == brute-force gather in
  both branches; FPS greedy-farthest property per step; ball_query picks are
  in-ball or the nearest point; SA chain shapes (B,128,512)->(B,256,128);
  FP shapes incl. M==1 expand branch and k=min(3,M) clamp; bound_xyz ranges
  (neg1_1/zero_1/none, extra dims untouched); chamfer self=0 + symmetric;
  build_model guards (SA_POINTS<=N_POINTS, len match, bad arch/range raise);
  decoder view (B,C*N)->(B,C,N). Added k=min(3,M) so SA_POINTS[1] < 3 cannot
  crash topk. Regen idempotent (byte-identical), 57 AE markers, check.py
  exit 0, tests 18/18. Still NOT executed - no torch on this box.
- 2026-11-24 — User-reported bug in ARCH="pointnet++": training crashed with
  "dimension out of range (expected [-1, 0], got 1)" at any sample size;
  "pointnet" unaffected. Root cause: farthest_point_sample used
  dist.max(dim=1).values.argmax(dim=1) — the .values is already 1-D (B,), so
  the second argmax(dim=1) is invalid. Fixed to dist.argmax(dim=1). The numpy
  mirror had the correct form, which is why it passed. Full audit of every
  dim-argument op in the model cell (chamfer, gather x3, topk, max/min/sum
  dims, expand/unsqueeze/view) re-checked by hand; diff is exactly the one
  line. Validator gained a FORBIDDEN pattern (max(dim=1).values.argmax) so this
  cannot regress. Regenerated + revalidated (58 AE markers), check.py exit 0,
  tests 18/18. Still not executed under torch - no torch on this box.
- 2026-11-24 — REAL execution under torch (new `pytorch` conda env created by
  user; installed pytorch 2.15.0 cpuonly + numpy + matplotlib via conda).
  Executed the actual notebook cells (tests/_tmp/exec_real.py runner, synthetic
  6-plot dataset in /tmp/nbtest): train_pointnet.ipynb defaults OK (20 epochs,
  label stats, eval RMSE/MAE + scatter); autoencoder.ipynb ARCH=pointnet
  defaults OK (N_SAMPLES=1 overfit mode, 50 epochs); ARCH=pointnet++ mse OK
  (loss 2.48 -> 0.99, the FPS fix confirmed - no more dim-out-of-range);
  pointnet++ + LOSS=chamfer + N_SAMPLES=all + PATIENCE=3 OK (early stopping
  fired, best checkpoint restored); pointnet + N_SAMPLES=all + PATIENCE=2 +
  OUTPUT_RANGE=zero_1 OK (recon xyz in [0,1]). Also a numpy torch-shim
  (tests/_tmp/torch_shim.py + exec_nb.py) executed all cells with torch-like
  dim errors before the real env existed. check.py exit 0, tests 18/18.
- 2026-11-24 — Embedding->label prediction added. autoencoder.ipynb: CKPT_PATH
  knob saves {arch, in_channels, n_points, latent_dim, output_range, sa_*,
  extra_dims, state_dict} after training (torch.save); both model classes got
  an encode() method. New notebooks/predict_from_embeddings.ipynb: loads the
  ckpt (torch.load weights_only=True), rebuilds the encoder via build_model
  from the saved config (model code extracted verbatim from autoencoder.ipynb
  at build time - no drift), freezes it (requires_grad_(False)), embeds all
  plots once (n, LATENT_DIM), trains a Linear(L->256)->ReLU->Dropout->Linear
  head on z with the same LABEL_KEY/VAL_FRAC/STANDARDIZE_LABELS/PATIENCE
  patterns as train_pointnet.ipynb; eval prints RMSE/MAE + true-vs-pred
  scatter + embedding-norm histogram. REAL torch 2.15 CPU round trip verified
  on the /tmp/nbtest synthetic set: AE pointnet -> ckpt -> predict (early
  stop fired, best head restored); AE pointnet++ -> ckpt -> predict with a
  different LABEL_KEY. Both NOTEBOOK EXECUTED OK. Structural: 62 AE + 53 pred
  markers, check.py exit 0, tests 18/18.
- 2026-11-24 — User-reported CUDA OOM (94.41 GB) in predict_from_embeddings:
  the notebook embedded ALL plots in one encoder forward, building a
  (n, 1024, N_POINTS) point-MLP intermediate on the GPU. Fixed by chunked
  encoding (EMBED_BATCH=32 knob, torch.cat of per-chunk encode). Validator
  FORBIDS the old full-batch stack pattern. Verified under real torch 2.15
  CPU: chunked vs single-batch encode identical for pointnet (max|diff|
  2e-7) and within FPS-seed noise for pointnet++ (max|diff| ~1e-3; FPS draws
  its seed point per batch row via torch.randint, so chunk boundaries shift
  the RNG sequence - expected, not a bug); full notebook re-executed with
  EMBED_BATCH=2 against the pointnet++ ckpt: OK, early stopping + best-head
  restore + eval all fine. 56 pred markers, check.py exit 0, tests 18/18.
- 2026-11-24 — Re-verification of the e85e067 OOM fix after user asked to
  check: regen byte-identical to committed notebook; 56 pred markers + the
  FORBIDDEN full-batch-stack pattern absent; check.py exit 0, tests 18/18.
  Memory math: old peak (n,1024,N_POINTS) float32 = 94.42 GB at n=1407,
  N_POINTS=16384 - matches the reported 94.41 GB; chunked peak at
  EMBED_BATCH=32 is 2.15 GB there (0.13 GB at N_POINTS=1024). Real torch:
  chunked==full for pointnet (2e-7), ++ within FPS-seed noise (~1e-3);
  pred notebook re-executed end to end vs both ckpts with EMBED_BATCH=2/4
  (early stopping + best-head restore + eval OK). GPU-transfer scan: only
  model/head/chunk-sized tensors hit the device now.
- 2026-11-24 — New notebooks/predict_all_labels.ipynb: one frozen-embedding
  head per label, shared settings. Embeddings computed once (EMBED_BATCH
  chunked), ONE randperm(SEED) train/val split reused for every label so
  metrics are comparable; per label: z-scored with train stats, head
  Linear(L,256)->ReLU->Dropout->Linear(256,1), PATIENCE/MIN_DELTA early stop,
  best-val head saved to HEADS_DIR/<LABEL>.pt with {label_key, latent_dim,
  y_mean, y_std, state_dict}; metrics.json (rmse/mae/r2/n_val/...) per label.
  Eval cell: per-label true-vs-pred scatter grid + normalized-RMSE and R2 bar
  charts + shared ||z|| histogram. R2 is null when the val split has <2
  points (ss_tot=0; NaN would be invalid JSON and crashed matplotlib bars -
  fixed to None/nan). Non-numeric labels skipped. REAL torch 2.15 CPU: ran
  end to end vs BOTH ckpts (pointnet + pointnet++), all 7 synthetic labels,
  heads + metrics.json written, early stop fired. 58 markers, check.py 0,
  tests 18/18.
- 2026-11-24 — User notes applied to ALL notebooks (patched surgically, each
  replacement asserted unique): (1) DROPOUT knob in every config cell, wired
  as nn.Dropout(DROPOUT) after ReLUs in every architecture (PointNetReg point
  MLP + head, PointNetAE enc/enc_fc/dec_fc, PointNet++ SA + FP + enc_fc/dec_fc
  + head, and the pred heads which had hardcoded Dropout(0.3)); (2)
  autoencoder eval now also reconstructs + plots a VAL sample (second 1x3
  scatter set) when a val split exists, with a printed skip note otherwise;
  (3) fitting notebooks now eval/plot the TRAIN split too: train_pointnet and
  predict_from_embeddings print train+val RMSE/MAE with side-by-side scatter
  panels; predict_all_labels draws train AND val per-label scatter grids.
  Caught by real torch run: pred notebooks embed a verbatim copy of the AE
  model cell, so patching the AE made their state_dict stale (unexpected
  keys enc_fc.4.*) - fixed by re-syncing the embedded cell from the patched
  autoencoder.ipynb (resync_pred.py). REAL torch 2.15 CPU reruns of all 4
  notebooks with DROPOUT=0.5: all OK (AE val-branch and no-val branch, pred
  train+val, predall 7 heads + metrics.json). Markers 36/72/59/63, check.py 0,
  tests 18/18.
- 2026-11-24 — User-reported wrong scatter extents in predict_all_labels
  (NUM_TREES axis to ~60,000 vs real max ~655). Root cause: the eval grid
  un-standardized BOTH series, but true comes from ys_t_all in RAW units -
  only the head output is standardized. True axis was inflated by ~y_std.
  Fixed: only pred is scaled by y_std/y_mean. metrics.json was already
  correct (train cell un-standardizes only the prediction). Verified under
  real torch 2.15 CPU with a scatter-hook runner (check_axis.py): all 7
  labels x train+val grids have true-axis max == raw split max exactly.
  Validator FORBIDS 'true = true * m["y_std"]'. 65 predall markers, check.py
  0, tests 18/18.
- 2026-11-24 — autoencoder.ipynb train cell now records per-epoch losses
  (history["train"]/["val"]) and plots a semilogy loss-over-epoch curve after
  the loop (train + val when a val split exists; train only in single-sample
  mode; honors early stopping since the history length follows the loop).
  Verified under real torch 2.15 CPU with a semilogy hook: N_SAMPLES=all ->
  labels ['train mse', 'val mse'], history 8/8; N_SAMPLES=1 pointnet++ ->
  ['train mse'] only, 5/0. 80 AE markers, check.py 0, tests 18/18.
- 2026-11-26 — All 4 notebooks gained optional dedicated validation dirs
  (VAL_FEATURES_DIR / VAL_LABELS_DIR; None = previous random VAL_FRAC
  split). autoencoder.ipynb also gained INIT_CKPT_PATH: warm-starts weights
  before training (strict load; arch mismatch -> ValueError). Verified under
  real torch 2.15 CPU (tests/_tmp/exec_nb_cases.py, 9 cases, logs in
  tests/_tmp/logs/): AE warm-start + dedicated val (plot_100 from val dir,
  "initialized weights from ... arch=pointnet"), AE arch-mismatch ->
  "ValueError: INIT_CKPT_PATH arch 'pointnet' != ARCH 'pointnet++'", AE/
  train_pointnet/pred/predall random-split fallback unchanged, pred/predall
  dedicated-val runs report val n=2 (predall n_val=2 per label, PLOT_AREA
  R2 null on constant label). Structural validator (markers + ast.parse of
  every code cell) PASSED; check.py 0; tests 18/18.
- 2026-11-26 — Full-repo review. plausdl package, prepare.py, check.py,
  tests/run_all.py re-read: no issues. Notebooks: custom AST linter
  (undefined names across chained cells) CLEAN; embedded AE model classes
  byte-identical across autoencoder/predict_from_embeddings/predict_all_labels.
  Fixes applied: .gitignore now covers dl_dataset/ + checkpoints/ (README
  quick-start + notebook default outputs at repo root); the 3 label notebooks
  raise a clear ValueError when only one of VAL_FEATURES_DIR/VAL_LABELS_DIR is
  set (was a bare TypeError in PlotDataset); AGENTS.md env section + README
  updated (pytorch env exists since 2026-11-26, all 4 notebooks documented,
  VAL_*/INIT_CKPT_PATH mentioned); one markdown line per notebook. Re-verified:
  validator PASSED, nb_lint CLEAN, real-torch exec 10/10 (incl. new
  pred_valdirs_half guard case), check.py 0, tests 18/18.
- 2026-11-26 — Second review pass. No TODO/FIXME/debug leftovers in source or
  notebooks; notebooks carry no stale outputs/execution counts; notes.md fully
  covered by the implementation; README quick-start paths/flags verified against
  ../plausibilitree (fia_helper.py --seed/-o/-r, run_pipeline.py --radius
  --seed --generate-dtm --understory all exist). CLI smoke via prepare.py
  itself: --help exit 0; nonexistent input exit 2; --subsample voxel without
  --voxel-res exit 2; real run on ../plausibilitree/examples/plot_demo exit 0
  (26988 -> 78 pts, neg1_1 range exactly [-1,1], float32, all 7 extra dims +
  meta + chm(303,350) + dtm(69,81) in the .npz, all 9 default labels in the
  .json). git clean; local main ahead of origin by the review commit only.
- 2026-11-26 — autoencoder.ipynb gained ARCH="pointmae" (Point-MAE style:
  FPS patch grouping into N_POINTS/MAE_GROUP_SIZE patches, random
  MAE_MASK_RATIO patch masking, transformer encoder/decoder, masked-points-only
  loss via masked_ae_loss; encode() stays mask-free for the predict notebooks).
  New knobs MAE_GROUP_SIZE/MASK_RATIO/DIM/DEPTH/DEC_DEPTH/HEADS, stored in the
  checkpoint under "mae"; predict notebooks' embedded model cell re-synced
  (byte-identical, nb_diff_models.py OK) and load mae=ckpt.get("mae").
  Verified under real torch 2.15 CPU, 14/14 exec cases (logs tests/_tmp/logs/):
  pointmae trains + saves ckpt with mae params, bad group size ->
  ValueError "MAE_GROUP_SIZE=100 must divide N_POINTS=256", pred + predall
  load the pointmae ckpt (arch=pointmae) and embed/predict incl. dedicated val
  dirs; all previous cases unchanged. validator PASSED, nb_lint CLEAN,
  check.py 0, tests 18/18.
- 2026-11-26 — PointMAE decoder-input leak fixed: forward() now feeds the
  shared mask_token (not the encoder's query output, which still encoded the
  masked patch's own features) at masked positions; model cell re-synced into
  both predict notebooks (nb_diff_models OK). Re-verified: validator PASSED
  (marker dec_in = torch.where), nb_lint CLEAN, real-torch 14/14 exec cases,
  check.py 0, tests 18/18. Overfit probe (1 sample, N=256, CPU): pointmae
  masked-L1 1.12 -> 0.68 over 150 epochs vs pointnet++ full-recon L1
  1.05 -> 0.45 over 30 epochs - not comparable (masked-only loss incl. extra
  dim channels vs full reconstruction); both still descending.
- 2026-11-26 — AE eval cell now also prints UNMASKED full-recon MSE (all
  channels + xyz-only) next to the masked metrics, so pointmae is comparable
  to pointnet/pointnet++ (whose loss covers all points). Probe on a structured
  synthetic cloud (8 sphere clusters, semantic=cluster id, tests/_tmp/
  probe_mae.py): pointmae xyz MSE 0.67 -> 0.12 over 400 ep (still descending)
  vs pointnet++ 0.21 -> 0.005 over 150 ep - pointmae learns, slower per epoch
  because only ~40% of patches are supervised; the printed masked loss also
  mixes in EXTRA_DIMS channels. Re-verified: validator PASSED, nb_lint CLEAN,
  model sync OK, real-torch 14/14 exec cases (logs show "unmasked MSE ... xyz
  ..." lines), check.py 0, tests 18/18.
- 2026-11-30 — scratch/exp harness validated end-to-end on synthetic data (make_demo_data.py: 24 plots -> prepare.py --normalize neg1_1 --subsample fps --n-fps 256, exit 0, 24/24 ok): run_exp.py split (18/6, split.json manifest, exit 0); train_ae via notebook cell-exec for ARCH pointnet/pointnet++/pointmae (3 runs, ckpts + ledger rows, exit 0; re-run skips as "already done"; --grid --shard i/n runs disjoint slices); embed (frozen encoder rebuilt from ckpt, embeddings npz 18x32/6x32, exit 0); probe (2 labels x 2 heads, 4 ledger rows, exit 0); supervised via train_pointnet.ipynb (val R2/RMSE harvested, exit 0); ridge closed-form numpy (exit 0); status prints ledger. check.py still 0 (scratch/ not scanned). Metrics on 24 plots/3 epochs are meaningless - mechanics only.
- 2026-11-30 — EXTRA_DIMS set to [] (xyz-only inputs) in all scratch/exp configs + run_exp.py fallback; re-validated xyz-only path on demo split: train_ae pointnet (ckpt in_channels=3, exit 0), embed (18x32/6x32 npz, exit 0), probe 4 rows exit 0. New run_ids as expected since config is part of the hash.
- 2026-11-30 — Ridge floor no longer uses *_id dims (tree_id/shrub_id/branch_id are identifiers, not signal); plot_features now has variants "xyz" (N + xyz stats, 13 dims) and "nonid" (+ height_above_ground/semantic_code/classification stats + semantic histogram, 30 dims). Validated on demo split: both variants x 2 labels, 4 ledger rows, exit 0, feature dims confirmed 13 vs 30. phaseC_ridge.json runs both variants.
- 2026-11-30 — Harness promoted from gitignored scratch/exp/ to tracked experiments/ (expcommon.py, run_exp.py, make_demo_data.py, configs/); .gitignore now ignores only experiments/ runtime outputs (artifacts/, embeddings/, work/, splits/, data/, ledger.jsonl, dl_dataset, checkpoints). NOTEBOOKS path updated to repo/notebooks; re-validated from experiments/: status exit 0, train_ae tiny pointnet exit 0 (same run_id 975c50d5cd75d6d6 as scratch run - hash is path-independent).
- 2026-11-30 — prepare.py --jobs N (multiprocessing over plots, default 1 = legacy shared-RNG path). check.py 0; tests/run_all.py 19/19 exit 0 incl. new t_parallel_jobs (jobs=2 twice -> identical statuses + byte-identical npz; jobs=1 same statuses; resume skip; jobs=0 -> exit 2). CLI on 24-plot synthetic dir, fps 256 seed 7: jobs=1/4/4 all exit 0, 24 ok; statuses identical across jobs; jobs=4 reruns byte-identical (sha256 over features/*.npz); jobs=1 vs jobs=4 bytes differ as documented (AGENTS.md).
- 2026-11-30 — experiments/run_exp.py gained `rank --split S [--probe-grid G]`: embeds + probes every ok train_ae run of the split (all resumable), then prints encoder ranking (mean best-head probe val R2 per label + per-label best encoder). Validated on demo split: exit 0, embed 18x32/6x32 + 4 probe rows + ranking table; re-run skips all 5 (exit 0).
- 2026-11-30 — Bug fix in experiments/run_exp.py: probe() and ridge_run() assumed labels was a list, but phase C grids use "labels": "all" (string) -> iterated chars, KeyError 'a' at run_exp.py:229. Root fix: normalize str -> [str] at function entry. Validated on demo split with the real phase C grids: probe (9 labels x 4 heads = 36 rows, exit 0), ridge (9 labels x 2 variants = 18 rows, exit 0), no KeyError.
