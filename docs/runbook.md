# Demonstration and release guide

## Five-minute practical

1. From a fresh checkout use Node 24, run `npm ci && npm run build && npm run preview`, then open the printed local address. The first model load transfers roughly 20 MB uncompressed. **Demo 1** should produce one face, a box, five points and seven scores.
2. Switch to **Compare models** and advance to **Demo 2**. Read the purple 2026 scores and orange 2020 scores. Explain why a change in the winning label is evidence of disagreement only.
3. Open the [occlusion experiment](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/#experiment) in a fresh tab. Verify mask 62 on Demo 2 with Happy selected. Try **Next label flip**, change the label and export the 81 paired results. See the [expected results](study/engineering-audit.md#occlusion-experiment).
4. Open a blank PNG or a two-person image with permission. Check that there is no score. Return to the demo with **Reset**.
5. For a hardware check, use your own camera with one consenting adult. Start, move slightly, turn away, return, then stop. Check that the camera indicator clears. Repeat while hiding the tab. Test denial separately. Automated tests use a synthetic video stream so that they need no physical device.
6. Export the observations before resetting. The labels array supplies vector order. Elapsed times are relative to source selection. Inference time excludes first model load, bitmap creation and drawing. The chart shows maxima, which can come from different classes on different frames.

## Release checklist

- Run `npm test`, `npm run build`, `npx playwright install --only-shell chromium` and `npm run test:browser`. Linux runners may need `--with-deps`. Automated tests include browser dimensions from 320 to 1280 pixels, a simulated camera, consent failure, late permission, group and blank inputs, export and same-origin requests.
- The **browser-release** job produces the **expression-lab** artifact. Upload the contents of `dist/` together to any static HTTPS host. Leave `assets/`, `licenses/`, `weights/`, both WebPs and the SVG beside `index.html`. No environment variables or server functions are required. Do not deploy the checkout, private files or the host-camera Flask service.
- Use a current browser with WebAssembly SIMD, Worker, OffscreenCanvas and createImageBitmap. Serve WebAssembly as `application/wasm` and ONNX as binary data. A missing model must return a real error instead of a fallback HTML page. Use relative paths and a trailing slash at a project URL. Enable compression. Revalidate HTML and model URLs on release. Only the generated hashed assets are immutable.
- [Camera access](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) requires localhost or HTTPS and permission. Use a top-level tab. Inspect the network panel for local GET requests and verify that images do not leave the browser. A direct file URL cannot reliably load a worker or models. For a downloaded artifact use `python3 -m http.server 8080 --bind 127.0.0.1` inside the extracted folder and open http://127.0.0.1:8080/.
- Keep the previous artifact for rollback. Replace the whole directory together if the sample, subpath, camera, WASM or export checks fail. CI produces the package. Publish the complete build separately to the root of the gh-pages branch with a .nojekyll file. Verify the home page and the #experiment link after GitHub Pages finishes deploying.

## Reproduce the December study

See the [study guide](study/README.md) for the labeled benchmark, new training runs, camera trials, desktop replays and PDF source. The automated browser suite runs without hardware. The separate physical test used Chrome with camera permission.

## Reproduce the synthetic pilot

Use Python 3.12 and separate environments for evaluation, conversion and the Python reference. The application itself uses the checked-in model files. Run from the project root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-evaluation.txt
.venv/bin/python -m unittest discover -s lab/tests -p 'test_*.py'
.venv/bin/python scripts/compare.py --repeats 10
```

To evaluate an independently labeled, licensed single-face collection, keep it outside the repository. Supply a JSON Lines file with one object per line, e.g. `{"path":"images/frame001.png","label":"neutral"}`. Paths are relative to the manifest. Choose from angry, disgust, fear, happy, sad, surprised and neutral. Run `.venv/bin/python scripts/compare.py --manifest /path/to/labels.jsonl --repeats 1`. Keep the output private. The confusion matrix uses true classes as rows and predictions as columns with abstention last. Accuracy includes abstentions as errors. Macro F1 averages all seven classes, assigning zero for absent classes with a zero denominator. Use a set with all classes represented.

## Recreate the browser weights

```sh
python3.12 -m venv .venv-convert
.venv-convert/bin/python -m pip install -r requirements-conversion.txt
.venv-convert/bin/python scripts/convert_models.py
```

Run the converter in a fresh process. On the Apple silicon test machine, loading ONNX 1.22 before TensorFlow 2.20 stalled during graph export. The converter loads TensorFlow first. Two consecutive clean processes completed all 32 probes with this order.

The script reads the existing historical HDF5 model and downloads two OpenCV Zoo artifacts from a pinned commit. It verifies source hashes and overwrites the three files under lab/public/weights. The old model is exported at opset 17 with a fixed batch of one. Conversion checks 32 seeded tensors against Keras with absolute and relative tolerances of 1e-5. The observed maximum absolute difference was 9.54 × 10⁻⁷. Conversion verifies numeric agreement on those tensors only. Graph serialization may change bytes across runs. Repeat browser tests before distributing regenerated weights.

## Earlier Python application

```sh
python3.12 -m venv .venv-reference
.venv-reference/bin/python -m pip install -r requirements.txt pytest pytest-cov ruff mypy
.venv-reference/bin/python -m pytest
.venv-reference/bin/ruff check src/
.venv-reference/bin/mypy src/ --ignore-missing-imports
```

The reference environment pins TensorFlow 2.20 because the 2.22 build failed during live tensor creation on this machine with NumPy 1.26. The checkpoint integration test actually executes the network. The Python GUI, Flask service, frontend under src/web/frontend and train.py predate this release. Use `.venv-reference/bin/python train.py --help` for the optional training CLI. Do not use its random split as the paired holdout evaluation.

## Viva prompts

- **Why keep the same detector in the browser comparison?** It gives both classifiers the same face location. The paired CPU experiment puts the old detector back to assess the effect of the complete designs.
- **Why align five points?** A similarity transform corrects position, scale and in-plane rotation before color classification. It cannot recover occluded details.
- **Why are there two sets of scores for one expression?** Each network learned a different distribution from different examples. A softmax total of one says nothing about calibration or the person's feelings.
- **Where did generative AI help?** Codex supported reconstruction, coding and verification. OpenAI image generation provided synthetic demonstration inputs. Neither service receives camera frames during use.

## Rebuild the report

Run `node scripts/report.mjs` after installing the browser test dependencies. The printable HTML uses the local comparison screenshot, the checked-in measurements transcribed in the results table and the installed Inter font. Review the generated PDF if any source material changes.
