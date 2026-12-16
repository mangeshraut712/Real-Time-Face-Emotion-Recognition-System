# Engineering record · December 2026

## What the team demonstrated

The final presentation’s aim and output (slides 5 and 16) and the report’s execution, input and output (printed pp. 48–50) define the acceptance test. A camera frame gets a face box, a top label and seven scores. The [first paper](research_paper.pdf) surveys graph matching, photomorphic comparison, PCA and cascades. A survey or a statement about face identification does not establish which expression classifier ran or its accuracy.

The local source folder contains edits from June 2024. Its inference script chooses the largest Haar face and sends a 64 × 64 grayscale crop divided by 255 to a Keras mini-XCEPTION model. The later training code requests 48 × 48 inputs and scales into [−1, 1]. The saved checkpoint expects 64 × 64. These differences make the reconstruction approximate. There is no frozen 2020 runtime or verifiable training split. The archive contains a bibliography in place of the FER2013 CSV.

The supplied model, the repository model and [Arriaga’s checkpoint](https://github.com/oarriaga/face_classification/blob/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5) have identical SHA-256 `59534287fdfb125e30a94400296c25ea9f5d706fca93dd8adbbbed916799ea0e`. This is a pretrained artifact. The archived README points to [Omar's example](https://github.com/omar178/Emotion-recognition). The report, slides and private prototype data stay outside the checkout. The first paper already present on GitHub matches the local copy.

[The pre-rebuild Git revision](https://github.com/mangeshraut712/Real-Time-Face-Emotion-Recognition-System/tree/5d258ca13ca5a7a9c1d2715f7041ba193e5773fe) already contained a later Python GUI, MediaPipe/Haar paths, Flask and React. The new work is the in-browser implementation, paired evaluation, tests and release materials. The two development eras differ in many ways. This is a retrospective, with no controlled estimate of time saved by coding assistance.

## Design and decision record

1. Recover the demonstrated behavior and original weights, preserve the existing Python project and exclude unrelated attendance and activity projects.
2. Move inference to the viewer. A remotely hosted Python process would otherwise open the host's webcam. A worker and single-threaded [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/deploy.html) keep processing local without a camera backend or external model CDN.
3. Process one frame at a time during steady camera use. Capture a bitmap up to 1280 pixels on its longer side, letterbox to 320 square and run [YuNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) in BGR. Decode at strides 8, 16 and 32 following the [OpenCV implementation](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_detect.cpp). Require score ≥ 0.75, suppress overlaps above 0.3 IoU and reject clipped crops smaller than 24 pixels per side. These are engineering defaults, not calibrated operating points.
4. Require exactly one detection. The modern path fits a nonreflective similarity transform to the eyes, nose and mouth corners. It feeds aligned 112 × 112 RGB in [−1, 1] to [Progressive Teacher with MobileFaceNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/facial_expression_recognition). The archived classifier uses the same bounding box without landmark alignment and receives grayscale in [0, 1]. Both return seven scores. The browser remaps modern output indices to 0, 1, 2, 3, 5, 6, 4 and applies stable softmax. Fear corresponds to the original “scared” label.
5. Display raw scores without cross-person smoothing. Discard stale requests after source changes. Clear the current prediction on zero or multiple detections. Stop the camera on tab hiding, reset or stop. Retain up to 300 successful predictions in memory until the next source change or reload. Exports may be sensitive even though they exclude the frame.
6. Exercise both numerical and interface behavior, publish a static build artifact and preserve the limitations alongside the results.

## Two comparisons answer different questions

**Classifiers sharing a browser detection.** In Chromium, the first synthetic smile produced Happy above 99.9% for both. On the second image, mini-XCEPTION ranked Neutral at 36.5% and Surprised at 30.2%. MobileFaceNet ranked Happy at 98.0%. Neither score is a calibrated probability of how the subject feels. See the [captured screen](screenshots/comparison.webp).

**Separate pipelines running on the same CPU.** [compare.py](../scripts/compare.py) fixes the frame width at 640, runs Haar with scale 1.1, five neighbors and a 30 × 30 minimum, then the largest grayscale crop through the converted historical model. It separately runs OpenCV YuNet at 320 square, alignment and MobileFaceNet. This approximates each design on one modern computer. OpenCV and browser pixel sampling and box handling differ. The models use a common CPU runtime. The browser runs both classifiers, so the CPU timings below do not measure UI frame rate.

Each of the two generated portraits was tested as supplied, at 30% intensity, with a 30° rotation, and at one quarter size on a black canvas. The blank and two-face controls test abstention. These transformations of one fictional subject are correlated. No ground truth for expression was assigned. Timings below are medians of ten runs per input after one warm-up, alternating order with one thread per engine, excluding file I/O, initial width normalization, model loading and rendering. Machine was an Apple M1 Pro with Python 3.12, OpenCV 4.11 and ONNX Runtime 1.32. [Raw measurements](experiment.json).

| Input | Haar + mini-XCEPTION | ms | YuNet + MobileFaceNet | ms |
|---|---|---:|---|---:|
| Smile | Happy | 33.51 | Happy | 15.60 |
| Smile, dim | Happy | 32.33 | Happy | 16.59 |
| Smile, rotated | No detection | 26.68 | Happy | 14.54 |
| Smile, small | Happy | 12.85 | Happy | 13.69 |
| Second | Happy | 28.86 | Happy | 14.92 |
| Second, dim | Happy | 25.72 | Happy | 15.59 |
| Second, rotated | No detection | 26.50 | Surprised | 14.40 |
| Second, small | Happy | 17.58 | Happy | 21.76 |
| Blank | No detection | 7.61 | No detection | 7.21 |
| Two faces | Scored largest | 29.47 | Withheld | 9.50 |

YuNet recovered the two rotated faces. The newer pipeline ran slower on both small portraits and changed its top label on the second rotation. The historical model switched from Neutral in the browser to Happy on the second image with Haar. Detector choice, scale and resampling can all affect the crop. This comparison cannot isolate one cause.

## Accuracy and responsible interpretation

[Arriaga et al.](https://arxiv.org/abs/1710.07557) report 66% on FER2013. The [OpenCV Zoo model card](https://github.com/opencv/opencv_zoo/blob/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/facial_expression_recognition/README.md) lists 88.27% on RAF-DB. Subtracting those accuracies would conflate independent datasets and protocols. The [December study](study/README.md) instead measures each path on a common set. In the browser, agreement with FER2013 labels increased by 4.54 percentage points. The ranking reversed on direct crops. See [Barrett et al.](https://doi.org/10.1177/1529100619832930) on context and variability in facial movements.

For a future validation, preregister a shared licensed, subject-disjoint split with independent expression annotations and representation across lighting, pose and capture devices. Freeze preprocessing and thresholds before evaluation. Report detection coverage, class support, confusion matrices, macro F1, per-class recall and paired uncertainty by subject. Include misses in the end-to-end denominator. Audit errors before considering any change in use. The supplied [evaluation command](runbook.md) computes the first set of metrics locally. The new training runs used the FER2013 JPEG release. Private student data stayed out of all experiments.


## Historical replay and labeled follow-up

The [archive index](study/archive-review.md) and [line trace](study/source-review.md) explain how the period reference differs from the later Tkinter files. Both applications ran with synthetic camera inputs. The archived training script and the live model disagree on input size and scaling. Two new baselines trained with independently documented data handling. See the [protocol](study/README.md) for reproduction commands, browser results, physical camera measurements and limitations.
