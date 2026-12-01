# RayBEV Lite control

The active detector is the 24 m camera-front YOLOX-Tiny control. Its BEV grid has 20 cm cells. Training uses the revised TRAIN annotations and pinned center-radius validation split.

```bash
bash scripts/launch_near24_fresh_heading.sh control
python scripts/show_near24_heading_epochs.py work_dirs/near24_fresh_heading --arm control --watch
```

The launcher defaults to two GPUs and global batch six. The server bundle and dataset setup are described in [the server runbook](work_dirs/near24_fresh_heading/SERVER.md). The primary board candidate is `work_dirs/near24_fresh_heading/control/last.pt` at epoch 20. Epoch 7 in `best_reliable.pt` passed the pinned FP32 gates and serves as a comparison. A new checkpoint still needs export parity, TIDL graph and quantization audits, and native validation. See the export and SDK 9.1 sections of [NEAR24.md](NEAR24.md).

## Native postprocessing

The accelerator produces eight raw dense tensors. Run the host decoder on the native result directory to recover metric 3D boxes and apply the same class-aware rotated BEV NMS used by PyTorch validation and TIDL scoring.

```bash
python scripts/decode_near24_board.py \
  --export /path/to/onnx_export \
  --package /path/to/board_package \
  --results /path/to/native_results \
  --output /path/to/detections.json
```

The default score threshold is 0.10. The checkpoint configuration supplies the NMS IoU threshold, which is 0.25 for the control. Suppression runs after box and heading decode in the 24 m center radius. Compare decoder time separately from native accelerator inference time.

## Next training comparison

Use epoch 20 as the reference. The balanced run showed that a good unsigned axis can coexist with poor polarity. A follow-up should preserve the control's heading supervision and add verified front/rear examples as a supplemental loss at labeled centers. Keep a control arm with identical initialization, sampling, rotation and optimizer settings. Report front/rear accuracy by original direction and range, unsigned axis error, and complete poses at 20–24 m.

For heavy vehicles, first measure class-agnostic center recall and then true-class recall on those matches. Few correct truck centers and zero bus matches are reason to collect and verify more independent tracks and to break down missed centers before tuning classification. Compare results on the same held-out drives.

Separate duplicate false alarms from detections in empty space before tuning NMS. Use targeted TRAIN hard negatives for the latter and report false positives per frame at matched recall. Measure P90 center error on a common matched set to distinguish localization gains from changes in which cars are detected.
