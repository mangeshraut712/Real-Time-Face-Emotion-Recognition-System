# Real Time Face Emotion Recognition System

**Expression Lab** revisits the 2019–20 JSPM RSCOE Computer Engineering project by Group 38. Compare the original seven-class neural network with a modern pipeline on the same face. The December 2026 edition runs inside a browser using local model files, a worker and WebAssembly.

![Two classifiers give different scores for the same synthetic portrait](docs/screenshots/comparison.webp)

## Run it locally

Use Node.js 24 and a current Chromium browser. From the repository root run

```sh
npm ci
npm run build
npm run preview
```

Open the localhost URL printed by Vite. Use `npm run dev` for development. The browser edition requires no Python environment, API key, webcam or cloud account.

1. Choose **Compare models**. Switch between the two synthetic portraits using the arrow beside **Demo**. Both models score real pixels on every run.
2. Choose **Open image** for a local JPEG, PNG or WebP up to 16 MiB, or **Start camera** for consenting live use. Keep one face in view. The overlay button hides the box and five landmarks.
3. **Stop camera** or hide the tab to release the camera. **Export** downloads the latest 300 scored frames as JSON, including both seven-element vectors, class order and timing, without images, landmarks or file names. **Reset** starts again with the first sample.

No microphone, identity matching, analytics or image uploads. Use these scores to study models. They cannot determine someone's internal state. Avoid attendance, grading, hiring, clinical or surveillance decisions. [Research on the limits of facial inference](https://doi.org/10.1177/1529100619832930).

## What changed

| Question | 2020 project lineage | December 2026 edition |
|---|---|---|
| How was it built? | Student engineering work before generative coding assistance | Codex-assisted implementation, synthetic examples and testing |
| How is a face located? | OpenCV Haar cascade, largest detection | YuNet with five landmarks, scores only a single detection |
| What does the model see? | 64 × 64 grayscale, mini-XCEPTION | Aligned 112 × 112 RGB, MobileFaceNet |
| What does the user see? | Camera box and seven scores | Live overlay, paired score bars, history, JSON export |
| Where does it run? | A Python desktop environment | The viewer’s browser on localhost or HTTPS |

Both editions use machine learning. In the browser, both classifiers share the new detector. The [paired CPU experiment](docs/engineering.md) separately reconstructs the historical detector and compares full pipelines. The code predating this rebuild also included a Flask dashboard, React UI and Python training tools. Those remain available for local reference.

On two synthetic portraits and three transformations of each, Haar detected **6 of 8** faces and YuNet **8 of 8**. The two misses were rotated inputs. There is no independently labeled test set in the submission, so these counts cannot establish an expression accuracy gain.

## December 2026 study

Open **Project notes** to switch between the four labeled comparisons and inspect class recall. We kept all 3,589 FER2013 PrivateTest images and counted abstentions as errors.

| Experiment | mini-XCEPTION | MobileFaceNet |
|---|---:|---:|
| Browser, shared YuNet | 47.81% | **52.35%** |
| Whole supplied crops, no alignment | **53.97%** | 45.67% |
| CPU, separate detectors | 28.84% | **52.47%** |

The browser gained 163 correct labels. Surprise alone gained 193 while Fear lost 81. The newer pipeline’s advantage depends on preprocessing and the class mix. Two additional models trained locally on 26,912 filtered images reached 45.56% (HOG with a linear SVM) and 50.60% (CNN). The [study guide](docs/study/README.md) documents the splits, camera tests, historical replay and limits on interpreting these results.

[Dissertation](docs/study/dissertation.pdf) · [Research manuscript](docs/study/paper.pdf) · [Defense slides with notes](docs/study/defense.pptx) · [Viva preparation](docs/study/viva.md) · [Page review](docs/study/archive-review.md) · [Code and manual review](docs/study/source-review.md)

**Earlier work and deployment** · [Initial synthetic pilot](docs/engineering-report.pdf) · [Experimental protocol and sources](docs/engineering.md) · [Measurements](docs/experiment.json) · [Group paper](docs/research_paper.pdf) · [Deployment and demo guide](docs/runbook.md)

## Test and package

```sh
npm test
npm run build
npx playwright install --only-shell chromium
npm run test:browser
```

Publish only the contents of `dist/` to an HTTPS static host. CI packages that folder as the **expression-lab** artifact. Relative URLs support project subdirectories. Use an HTTP server even for local review. See the [runbook](docs/runbook.md) for model conversion, Python tests and deployment checks.

## Credits

The original group included Shriraj Hagawane, Pradip Kakade, Mangesh Raut and Tejas Gosavi, guided by Prof. Dr. Makarand Shahade. The archived manual credits [Omar's example](https://github.com/omar178/Emotion-recognition) and [Octavio Arriaga's project](https://github.com/oarriaga/face_classification). The new models come from [OpenCV Zoo](https://github.com/opencv/opencv_zoo). The browser uses [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html). The two synthetic portraits were generated with OpenAI image generation.

Original code is [MIT licensed](LICENSE). See the [model notices](lab/public/weights/NOTICE.txt) and [dependency licenses](lab/public/licenses/) for separate terms.
