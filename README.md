# Expression Lab

**[Open the live website ↗](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/)** · **[Try the heatmaps ↗](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/#experiment)** · [2020 vs 2026](#2020-vs-2026) · [Test results](#test-results) · [Run locally](#run-locally) · [Project resources](#project-resources)

**Expression Lab** revisits Group 38’s 2019–20 Computer Engineering project at JSPM RSCOE. Run the original mini-XCEPTION model and the newer MobileFaceNet model side by side on the same face. Everything runs in your browser. The two built-in portraits work without a camera, account or API key.

[![Demo 2 with a mask beside the mouth. Two heatmaps show opposite effects of hiding different parts of the face.](docs/screenshots/occlusion.png)](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/#experiment)

**What changes the prediction?** [Open Demo 2 with heatmaps](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/#experiment). Hiding one patch beside the mouth drops MobileFaceNet’s Happy score from **98.04% to 5.51%**. Its leading label changes to Neutral. The older model already ranked Neutral first. Drag the mask, choose another label or jump to the next change. [Inspect all 81 trials](docs/study/engineering-audit.md#occlusion-experiment).

**Benchmark at a glance.** On 3,589 FER2013 images, the browser’s newer pipeline scored **52.35%** accuracy against **47.81%** for the earlier model. On whole crops without alignment, the earlier model led. [See why the ranking changes](#test-results).

Select the same input for both models and compare their scores. Predictions describe model outputs and cannot establish how a person feels.

[Comparison script](scripts/compare.py) · [Engineering notes](docs/engineering.md) · [Runbook](docs/runbook.md)

## Try the live demo

1. **Choose an input.** Use a demo portrait, open a JPEG, PNG or WebP up to 16 MiB, or select **Start camera** and grant permission. Keep one consenting person in view.
2. **Compare predictions.** Toggle the box and landmarks with the overlay button. Switch between **Analysis** and **Compare models**. Open **Project notes** to explore four experiments and the results for each expression.
3. **Test a prediction.** Choose **Explore heatmaps** or **Freeze & explore heatmaps**. Freezing stops the camera. Both classifiers rescore the same 81 masked variants. **Export data** saves the experiment separately. Close the dialog to discard its snapshot.
4. **Save or clear the session.** Stop the camera or hide the tab to release it. **Export** saves up to 300 scored frames as JSON with both score vectors, class order and timings. **Reset** clears the history and returns to Demo 1.

<details>
<summary><strong>More screenshots · Compare models, mobile analysis and Project notes</strong></summary>

[![Live comparison on Demo 2. MobileFaceNet ranks Happy at 98.0% and mini-XCEPTION ranks Neutral at 36.5%.](docs/screenshots/live-comparison.png)](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/)

*Try this example on the [live site](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/). Select **Compare models** and use the arrow beside **Demo** to switch to the second synthetic portrait. The models share a face detector and disagree on the leading label.*

<p align="center">
  <img src="docs/screenshots/live-mobile.png" width="300" alt="Mobile analysis view with a synthetic portrait, face landmarks, camera controls and seven scores">
  <img src="docs/screenshots/live-study.png" width="300" alt="Mobile Project notes showing the FER2013 browser comparison and recall for each label">
</p>

</details>

**Privacy and interpretation.** Images and camera frames stay on your device. The app requests video only. Exports omit images, landmarks and filenames, but the scores may still be sensitive. The labels describe visual patterns and cannot establish how someone feels. Avoid using them for attendance, grading, hiring, medical decisions or surveillance. [Research on the limits of facial inference](https://doi.org/10.1177/1529100619832930)

## 2020 vs 2026

**Both editions use machine learning.** The 2020 team developed the project without generative AI assistance. In December 2026, Mangesh Raut used Codex to review the archive, rebuild the app, run tests and document the results. The two projects lack comparable time records, so the study cannot quantify developer time saved.

| Feature | 2020 desktop demonstration | December 2026 browser edition |
|---|---|---|
| Setup | Python, OpenCV, TensorFlow and Keras on the camera computer | Static HTTPS site with TypeScript, a Web Worker and ONNX Runtime Web |
| Input | Local webcam, resized to 300 pixels wide in the period reference | Camera, local image or two synthetic portraits |
| Face detection | Haar cascade selects one rectangle | YuNet detects a face and five landmarks on a padded 320 × 320 image |
| Multiple faces | The reference selects one candidate | Scores appear only for exactly one usable detection |
| Classifier | Pretrained mini-XCEPTION checkpoint in HDF5 | The original weights converted to ONNX plus MobileFaceNet trained with Progressive Teacher |
| Model input | 64 × 64 grayscale crop scaled to [0, 1] | Original branch keeps the grayscale crop. Modern branch aligns the eyes, nose and mouth to 112 × 112 RGB scaled to [−1, 1] |
| Output | Face box, leading label and seven bars in two windows | Paired scores, overlay, 16-frame agreement and label changes, interactive heatmaps and JSON export |
| Evaluation | Report screenshots and a working demonstration. The submission lacked a reproducible labeled test split | Historical replay, paired tests on 3,589 images, two new training runs and camera checks |
| Distribution | Desktop source, manual and checkpoint | [GitHub Pages](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/), a downloadable build from CI and the preserved Python tools |

### The same portrait in the historical program

<p align="center">
  <img src="docs/screenshots/replay-face.png" width="300" alt="Reconstructed OpenCV face window on Demo 2 with a red Haar rectangle and a Happy label">
  <img src="docs/screenshots/replay-scores.png" width="300" alt="Reconstructed probabilities window showing Happy at 55.73% and Neutral at 41.50%">
</p>

These two windows come from a **2026 replay** of the [period launcher](https://github.com/omar178/Emotion-recognition/blob/e30a7e802e9ab55e83393e024d9b317d4f465698/real_time_video.py) using the archived weights and the same Demo 2 portrait shown above. With the Haar crop, mini-XCEPTION ranked **Happy at 55.73%**. With the browser’s YuNet crop, the same weights ranked **Neutral at 36.5%**. Changing the face rectangle and resampling can change the result even when the classifier stays fixed.

The April 2020 report names that launcher, and the archived manual matches the upstream README byte for byte. The exact local launcher and package versions were unavailable. The surviving Tkinter code dates from 2024 and uses 640-pixel frames. Its [replay](docs/study/desktop.json) retained the previous scores on a blank frame. The browser clears the current prediction when the face disappears. See the [source review](docs/study/source-review.md) and [recorded reference scores](docs/study/reference.json).

## Test results

**With a shared browser detector, the newer pipeline matched 163 more labels out of 3,589, a gain of 4.54 percentage points.** On whole images without detection or alignment, the earlier model led by 8.30 points. The ranking depends on how the models receive the face.

All figures below come from December 2026 runs on the same [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) PrivateTest images. Accuracy counts every missing prediction as an error. Coverage is the share of images that received a prediction.

| Experiment | mini-XCEPTION accuracy | MobileFaceNet accuracy | Coverage, earlier / newer |
|---|---:|---:|---:|
| [Browser with shared YuNet](docs/study/browser.json) | 47.81% | **52.35%** | 94.65% / 94.65% |
| [Full supplied crops, no alignment](docs/study/evaluation.json) | **53.97%** | 45.67% | 100% / 100% |
| [CPU with separate Haar and YuNet detectors](docs/study/evaluation.json) | 28.84% | **52.47%** | 56.39% / 94.65% |

The browser returned 3,397 paired predictions and skipped 192 images. Correct predictions rose from 1,716 to 1,879. Macro F1, which gives each class equal weight, rose from 41.24% to 43.93%. The exploratory 95% paired image bootstrap interval for the accuracy gain was +2.90 to +6.21 points.

A [separate reconstruction](docs/study/historical.json) using the period program’s 300-pixel resize and box ordering scored 31.46% with 57.06% coverage. The CPU comparison above uses common 320-pixel inputs. The different detection rates explain part of the gap between those complete pipelines.

### Which expressions improved?

Surprise contributed **193 additional correct labels**, more than the overall gain. The newer model missed 81 more Fear examples and 57 more Angry examples. Recall is the percentage of all images with a given label that the model classified correctly, including missed detections in the denominator.

| FER2013 label | Images | Earlier recall | Newer recall | Change in correct labels |
|---|---:|---:|---:|---:|
| Angry | 491 | 37.1% | 25.5% | −57 |
| Disgust | 55 | 21.8% | 38.2% | +9 |
| Fear | 528 | 25.4% | 10.0% | −81 |
| Happy | 879 | 86.8% | 89.2% | +21 |
| Sad | 594 | 28.1% | 30.8% | +16 |
| Surprise | 416 | 28.1% | 74.5% | +193 |
| Neutral | 626 | 54.5% | 64.4% | +62 |

### Two models trained from scratch

The study removed exact test matches, repeats and conflicting labels from the development data. It used 26,912 training images and 3,519 validation images. Both experiments below used whole crops. The live demo uses the two pretrained models described above.

| Training run | Validation accuracy | Test accuracy | Macro F1 |
|---|---:|---:|---:|
| [HOG features and linear SVM](docs/study/hog.json) | 45.58% | 45.56% | 36.92% |
| [Six-convolution CNN](docs/study/cnn.json) | 50.33% | 50.60% | 37.39% |

The CNN missed all 55 Disgust examples. The dataset lacks participant identifiers. The pretrained models’ prior exposure to these images is unknown. These results measure agreement with benchmark labels. Accuracy on new people or live video remains unverified. The [study guide](docs/study/README.md) explains the filtering rules, checkpoint selection and paired analysis.

### Camera and deployment checks

| Test | Observed result |
|---|---|
| [Synthetic detection pilot](docs/experiment.json) | Haar detected 6 of 8 single-face inputs. YuNet detected all 8. Both Haar misses involved rotation. |
| [Local physical camera](docs/study/physical.json) | 1,095 responses in 90 seconds, 12.17 per second. The stream stopped and released. |
| [Local synthetic stream](docs/study/synthetic.json) | 2,167 responses in 180 seconds, 12.04 per second. The stream stopped and released. |
| [Public website](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/) | Chrome processed 366 frames in 30 seconds with Compare models selected. Both models returned scores on 365 frames. The camera released on stop. |

The physical camera trial preceded the heatmap update. Automated tests use a synthetic camera stream for the freeze and cleanup checks. The live check also covered demo switching, image selection, JSON export, permission denial, reset and mobile layouts. Worker response rates include skipped classifications. They measure throughput on the test computer.

## Run locally

Use Node.js 24 and a current Chromium browser. From the repository root run

```sh
npm ci
npm run build
npm run preview
```

Open the localhost URL Vite prints. Use `npm run dev` for development. The browser app requires no Python environment. For the desktop replay, use the [maintained instructions](docs/study/README.md#recreate-the-desktop-demonstrations) with TensorFlow 2.20.0 and Keras 3.16.0.

### Test and publish

```sh
npm test
npx playwright install --only-shell chromium
npm run test:browser
```

[GitHub Actions](https://github.com/mangeshraut712/Real-Time-Face-Emotion-Recognition-System/actions/workflows/ci.yml) builds the **expression-lab** artifact and checks the Keras model against the deployed ONNX weights. [GitHub Pages](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/) serves the [gh-pages branch](https://github.com/mangeshraut712/Real-Time-Face-Emotion-Recognition-System/tree/gh-pages). Publish the complete contents of `dist/` at the branch root and retain `.nojekyll`. Keep the source checkout, Python services, training data and private archives off the web host.

## Project resources

| Topic | Materials |
|---|---|
| 2019–20 submission | [Original group paper](docs/research_paper.pdf) · [Page-by-page review](docs/study/archive-review.md) · [Code, manual and prototypes](docs/study/source-review.md) |
| 2026 research | [Dissertation](docs/study/dissertation.pdf) · [Research manuscript](docs/study/paper.pdf) · [Reproduce the study](docs/study/README.md) |
| Presentation | [Defense slides with speaker notes](docs/study/defense.pptx) · [Viva questions and demo guide](docs/study/viva.md) |
| Project review | [Source credits, design diagrams, acceptance tests and SPPU requirements](docs/study/engineering-audit.md) · [Demo 2 data](docs/study/occlusion-demo.json) |
| Engineering | [Architecture and model sources](docs/engineering.md) · [Initial synthetic pilot](docs/engineering-report.pdf) · [Deployment runbook](docs/runbook.md) |

## Credits

The [engineering review](docs/study/engineering-audit.md) traces the archived model, the activity prototype’s 16-frame window and the new code. The original group included Shriraj Hagawane, Pradip Kakade, Mangesh Raut and Tejas Gosavi, guided by Prof. Dr. Makarand Shahade. The archived manual credits [Omar's example](https://github.com/omar178/Emotion-recognition) and [Octavio Arriaga's project](https://github.com/oarriaga/face_classification). The newer detector and classifier come from [OpenCV Zoo](https://github.com/opencv/opencv_zoo). The browser uses [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html). The two synthetic portraits were generated with OpenAI image generation.

Original code is [MIT licensed](LICENSE). See the [model notices](lab/public/weights/NOTICE.txt) and [dependency licenses](lab/public/licenses/) for separate terms.

[Repository guide](REPOSITORY_GUIDE.md) · [Contributing](CONTRIBUTING.md) · [Agent instructions](AGENTS.md)
