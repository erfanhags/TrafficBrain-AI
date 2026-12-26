# ارزیابی شمارش خودرو

برای هر ویدئو یک فایل مستقل مثل نمونهٔ زیر بسازید. شمارهٔ فریم از یک شروع می‌شود. در خط افقی از چپ به راست، حرکت رو به پایین A_to_B است. فریم عبور نقطهٔ وسط لبهٔ پایین کادر را ثبت کنید. هر خودرو فقط یک بار شمارش می‌شود. فایل نمونه ساختگی است.

## Reproduce the synthetic check

From the repository root, no ML dependencies required:

    python -m src.evaluate examples/counting/truth.csv examples/counting/predictions.csv --tolerance 5

Expected TP 1, FP 2, FN 1, F1 0.4. One duplicate and one reversed direction are intentional.

## Evaluate a held-out clip

1. Freeze a line and model configuration on separate development footage. Label the first crossing of each physical vehicle independently of the predictions. Use the original video frame numbers, starting at 1. For a left-to-right horizontal line A_to_B means downward. For any oriented line it means negative to positive signed side. Classes are car, bus, truck and motorcycle.
2. Run the dashboard or API. Download the corresponding crossing CSV. Check that the entire clip was processed. Never pool raw frame numbers from multiple clips.
3. Choose a tolerance before testing (5 frames at 25 fps equals 200 ms). Run:

       python -m src.evaluate truth.csv traffic_events.csv --tolerance 5 > report.json

4. The evaluator pairs events one-to-one within the inclusive window by class and direction, regardless of tracker ID. Report TP, FP, FN, F1 and absolute count error together. Undefined ratios are null. Sum TP/FP/FN across clips before computing micro scores. These are crossing metrics, not detector mAP or identity tracking scores.

## Measurement notes

VideoProcessor uses analytics.crossing_margin_px (2 px in config.yaml). Positions inside the band do not change the last stable side. Set to 0 for exact line contact. Intersection uses the straight path between stable observations. Set crossing_max_gap_frames to a positive integer to reject jumps after missing frames, at least as large as frame_stride. Null disables the limit. The standalone src.main launcher uses zero margin and now exports one-based event frames.

frames_processed counts decoded frames for compatibility. frames_analyzed excludes skipped frames. analysis_fps is frames_analyzed / processing_seconds over the processing loop including decode, drawing, output and interactive pauses. It excludes model initialization and API transcoding. For comparisons disable the preview and record hardware, weights, stride, resolution and video output settings. fps is source playback rate.

Run python -m unittest discover -s tests from the project root. The video regression uses synthetic MJPEG and controlled tracks, not real model inference.
