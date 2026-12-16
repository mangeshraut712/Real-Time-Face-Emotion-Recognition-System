# Reproducing the December 2026 study

[Dissertation](dissertation.pdf) · [Manuscript](paper.pdf) · [Defense slides](defense.pptx) · [Viva guide](viva.md) · [Archive review](archive-review.md) · [Code trace](source-review.md)

Run commands from the repository root. The application uses the checked-in weights. Training and the historical replays are independent experiments. They require additional inputs and environments. The two private archive directories sit beside the checkout.

## What the comparison measures

All nine results count every one of the 3,589 PrivateTest images, including those with no score. Rows in the matrices are true labels and columns are predicted labels. The eighth column records abstentions. The seven labels follow the order stored in each file. The application calls the Surprise class “Surprised”.

| Record | Question | Result |
|---|---|---|
| [Browser](browser.json) | With one detector and two preprocessing paths, which gets more labels right? | 1,716 vs 1,879 correct, with 192 common abstentions. |
| [CPU](evaluation.json) | Does the ordering survive a change of input? | Whole-crop scores favor mini-XCEPTION. Separate detectors favor YuNet and MobileFaceNet. |
| [Period rule](historical.json) | What happens with the 300-pixel Haar rule and historical box ordering? | 1,129 correct and 2,048 scored. This is a 2026 reconstruction. |
| [HOG](hog.json) and [CNN](cnn.json) | What can we train with traceable partitions? | 1,635 and 1,816 correct on supplied crops. The best CNN checkpoint was first reached at epoch 13. |
| [Period replay](reference.json) and [desktop replay](desktop.json) | Do the two launchers work with the original weights? | Both display seven scores and release the synthetic camera. The Tkinter program retains stale scores on a blank frame. |

The paired bootstrap samples per-image differences in correctness with replacement, using 3,000 draws of 3,589 rows and seed 38. The browser gain is 4.54 percentage points with an exploratory 95% interval of 2.90–6.21. Repeated people, duplicate images, unknown pretraining overlap and unverified labels limit interpretation. FER2013 has no participant keys here. No claim about unseen individuals, live accuracy or time saved by coding assistance follows.

## Build and check without a dataset

```sh
npm ci
npm run build
npm test
npx playwright install --only-shell chromium
npm run test:browser
python3.12 -m venv .venv-study
source .venv-study/bin/activate
python -m pip install -r requirements-study.txt
python -m unittest discover -s lab/tests -p 'test_*.py'
node scripts/study-publications.mjs
```

The Python tests independently calculate accuracy, coverage, seven-class macro F1 and recall from every confusion matrix. The publication script prints the PDFs in this directory. Its tables and validation plot read the aggregate JSON. Review the narrative and defense slides when changing measurements.

For browser benchmarking and camera trials, run the following command in another terminal from the same checkout. Keep this server running during those tests.

```sh
python3 -m http.server 4174 --bind 127.0.0.1 --directory dist
```

## Recreate the labeled experiments

Obtain the [FER2013 JPEG release by Manas Sambare](https://www.kaggle.com/datasets/msambare/fer2013) under its dataset terms. The archive used here has SHA-256 `9f3422c7a45b676c2965ef4fc5f3099932aa98fd13eaaa2c254f620a9894a6e9`. Keep the ZIP private. ZIP repackaging can change its digest. Check split counts and decoded image statistics before comparing releases. The [original challenge](https://arxiv.org/abs/1307.0414) provides historical context.

```sh
mkdir -p output/study
ZIP="$PWD/output/study/fer2013.zip"
shasum -a 256 "$ZIP"
python scripts/fer_evaluate.py "$ZIP" output/study/evaluation.json
python scripts/fer_historical.py "$ZIP" output/study/historical.json
python scripts/fer_browser.py "$ZIP" output/study/browser.json
python scripts/fer_train.py "$ZIP" hog
python scripts/fer_train.py "$ZIP" cnn
```

The CNN command uses Apple MLX on an Apple silicon Mac. The other experiments use CPU or Chromium. The pinned learner seeds are 38. Hardware, decoding libraries, numerical kernels and runtime versions may affect results. New training runs replace local `output/study/linear.npz` and `cnn.safetensors`. Neither is shipped to browsers. Use `--out output/another-run` to retain a previous training run.

The loader checks image dimensions, recovers splits by filename prefix and gives PrivateTest priority over PublicTest, then Training. It removes overlapping exact pixel hashes, conflicts and repeats only from the lower-priority development partitions. It retains all PrivateTest rows, including 17 repeated rows. The model comparison uses bilinear enlargement to 320 square, with a separate 300-pixel period experiment. See [the engineering notes](../engineering.md) for weight provenance and preprocessing.

## Camera and endurance checks

Only run the physical command with consent and an installed Chrome browser. It uses a real video device. The synthetic command supplies a generated portrait from a local canvas. Both output timing summaries and stop the stream. Neither writes camera images. Use the server on port 4174.

```sh
node scripts/camera-soak.mjs --physical 90
node scripts/camera-soak.mjs --synthetic 180
```

The [initial camera](camera.json) and [canvas](endurance.json) measurements in the publications came from the earlier local build on port 4173. Its inference worker had the same SHA-256 as this release, `e1889ff88461609de080ec984e482e19aaca1d361ad0bbbb350f6949fd7ff82b`. A fresh JSPM build on 4174 reproduced the full browser benchmark JSON byte for byte. The [physical repeat](physical.json) and [synthetic repeat](synthetic.json) ran concurrently on this build. Timing is per worker response, including abstentions, under varying machine load. These are functional checks. No raw camera frames or expression labels from the operator are retained.

## Recreate the desktop demonstrations

Use a separate Python 3.11 environment with Tk support. The maintained replay uses TensorFlow 2.20.0, Keras 3.16.0 and NumPy 1.26.4. The earlier versions in the dissertation and desktop.json document the initial run. Both launchers reproduced the original displayed scores after the upgrade. See the [source review](source-review.md) for the compatibility decision and evidence for the pinned upstream launcher. The replay harness checks that launcher's SHA-256 and replaces its camera with synthetic samples. The second command imports the preserved program from the private submission and needs a graphical session. Only run reviewed local source.

```sh
python3.11 -m venv .venv-replay
source .venv-replay/bin/activate
python -m pip install -r requirements-replay.txt
mkdir -p output/study
curl -fL https://raw.githubusercontent.com/omar178/Emotion-recognition/e30a7e802e9ab55e83393e024d9b317d4f465698/real_time_video.py -o output/study/real_time_video.py
python -B scripts/replay_upstream.py output/study/real_time_video.py
python -B scripts/replay_archive.py "../2020 submission/BE-B 38 Code and Manual(Read Me)"
```

The reference and Tkinter replays use the original Keras weights. The historical batch test deliberately keeps the period geometry while using the converted model. No original April 2020 runtime freeze or private launcher was found. The saved manual, screenshots and hash matches establish provenance only to the extent described in the review. The three other prototypes were traced statically to avoid records changing or personal images leaving the machine.

### Check the deployed model against the maintained replay

The same check runs in GitHub Actions on Python 3.11. It uses only the two bundled synthetic images at widths of 300 and 640 pixels. For each detected crop it compares all seven Keras scores with the deployed mini-XCEPTION ONNX file at absolute and relative tolerances of 1e-5. The check needs no historical launcher, private files, camera or display.

```sh
python -m pip install -r requirements-replay.txt -r requirements-evaluation.txt
python -m pip check
python scripts/verify_replay.py
```
