// Rebuild both publications from the local aggregate measurements.
import fs from "node:fs";
import { chromium } from "playwright";
const read = (k) => JSON.parse(fs.readFileSync("docs/study/" + k + ".json"));
const [web, cpu, period, cnn, hog, cam, sim] = [
  "browser",
  "evaluation",
  "historical",
  "cnn",
  "hog",
  "camera",
  "endurance",
].map(read);
const { shared_mini: a, shared_mobile: b } = web.results;
const labels = web.classes.map((x) => x[0].toUpperCase() + x.slice(1));
const pct = (x, n = 2) => (100 * x).toFixed(n) + "%";
const data = (file) => fs.readFileSync(file).toString("base64");
const screenshot = `<img alt="The app compares two classifiers on a generated portrait" src="data:image/webp;base64,${data("docs/screenshots/comparison.webp")}">`;
const css = `@page{size:A4;margin:0}
@font-face{font-family:Inter;src:url(data:font/woff2;base64,${data("node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2")})}
*{box-sizing:border-box}body{margin:0;color:#19213b;font:15px/1.48 Inter,Arial;font-variant-numeric:tabular-nums;print-color-adjust:exact}
section{position:relative;width:210mm;height:297mm;padding:16mm 19mm 22mm;break-after:page}
section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;color:#5144c1;font-size:12px;font-weight:660;letter-spacing:1.2px;text-transform:uppercase}
header{padding-bottom:16px;border-bottom:1.5px solid #5144c1;margin-bottom:30px}
footer{position:absolute;bottom:12mm;left:19mm;right:19mm;border-top:1px solid #b3bad2;padding-top:12px;font-size:11px;color:#45516b}
h1,h2,h3,p,figure{margin:0 0 14px}
h1{font-size:38px;line-height:1.12;letter-spacing:-1.4px;margin-bottom:22px}
h2{font-size:21px;letter-spacing:-.4px;line-height:1.2;margin-top:26px;margin-bottom:10px}
h3{font-size:15px;color:#5144c1;margin-top:22px;margin-bottom:5px}
.lead{font-size:20px;line-height:1.4;color:#4439ac;letter-spacing:-.25px;margin-bottom:24px}
img{width:100%;display:block;border:1px solid #d7dbe7}
small,figcaption{display:block;color:#536078;font-size:13px;line-height:1.5;margin:8px 0 16px}
table{width:100%;border-collapse:collapse;margin:20px 0 12px;font-size:14px}
td,th{padding:7px 7px;border-bottom:1px solid #dae0ec;text-align:right}
th{color:white;background:#242e4c;font-weight:570}td:first-child,th:first-child{text-align:left}
td:first-child{font-weight:600}tr:nth-child(even){background:#f3f4fa}
.matrix td,.matrix th{padding:5px 5px}
a{color:#4035a2;text-decoration:underline;text-underline-offset:2px}
.cover{background:#19213b;color:white}.cover header,.cover footer,.cover .lead{color:#ade1da;border-color:#72979c}
.cover h1{font-size:52px;margin-top:44px;letter-spacing:-2.3px}
.cover img{margin:36px 0 28px;border:none}.cover p{margin-bottom:5px}
.paper{font:15.5px/1.36 Georgia,serif}
.paper h1,.paper header,.paper footer,.paper h2,.paper table,.paper small,.paper figcaption{font-family:Inter,Arial}
.paper h1{font-size:32px}.paper h2{font-size:18px;margin-top:21px}
.paper td,.paper th{padding:5px}.paper table{font-size:13px}
.paper .bib p{font-size:12.5px;margin-bottom:7px}.bib p{font-size:14px;line-height:1.43;margin-bottom:12px}
svg{width:100%;display:block}
`;
function table(header, rows) {
  return `<table><thead><tr>${header.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function matrix(m) {
  return `<div class="matrix">${table(
    [
      "True label",
      "Ang.",
      "Dis.",
      "Fear",
      "Hap.",
      "Sad",
      "Sur.",
      "Neu.",
      "Skip",
    ],
    m.confusion_last_column_abstain.map((row, i) => [
      labels[i],
      ...row.map(
        (v, j) =>
          `<span style="${i === j ? "font-weight:800;color:#4434bc" : ""}">${v}</span>`,
      ),
    ]),
  )}</div>`;
}
const split = table(
  ["Partition", "Rows", "Distinct", "Overlap", "Conflicts", "Used"],
  ["Training", "PublicTest", "PrivateTest"].map((k) => {
    const x = web.counts[k];
    return [
      k,
      ...[
        x.raw,
        x.distinct,
        x.overlapping_hashes,
        x.conflicting_hashes,
        x.retained,
      ].map((i) => i.toLocaleString("en-US")),
    ];
  }),
);
const scores = table(
  ["Method", "Correct", "Coverage", "Accuracy", "Macro F1"],
  [
    ["Browser · mini-XCEPTION", a],
    ["Browser · MobileFaceNet", b],
    ["Crop · mini-XCEPTION", cpu.results.mini],
    ["Crop · MobileFaceNet", cpu.results.mobile],
    ["CPU · Haar and mini", cpu.results.haar_mini],
    ["CPU · YuNet and Mobile", cpu.results.yunet_mobile],
    ["Period rule · Haar at 300", period.results.upstream300],
    ["New · HOG and linear SVM", hog.results.hog],
    ["New · convolutional net", cnn.results.cnn],
  ].map(([k, m]) => [
    k,
    m.correct.toLocaleString("en-US"),
    pct(m.coverage),
    pct(m.accuracy_including_abstentions),
    pct(m.macro_f1_seven_classes),
  ]),
);
const recall = table(
  ["Label", "Images", "mini-XCEPTION", "MobileFaceNet", "Net correct"],
  labels.map((l, i) => {
    const diff =
      b.confusion_last_column_abstain[i][i] -
      a.confusion_last_column_abstain[i][i];
    return [
      l,
      web.counts.PrivateTest.support[i],
      pct(a.recall[i], 1),
      pct(b.recall[i], 1),
      (diff > 0 ? "+" : "") + diff,
    ];
  }),
);
const run = table(
  ["Track", "Duration", "Analyses", "Rate / s", "Median", "P95"],
  [cam, sim].map((r, i) => [
    i ? "Synthetic" : "Physical",
    r.elapsed.toFixed(1) + " s",
    r.frames,
    r.Hz.toFixed(2),
    r.median.toFixed(1) + " ms",
    r.p95.toFixed(1) + " ms",
  ]),
);
function curve() {
  const x = (i) => 55 + i * 40,
    y = (v) => 178 - 440 * (v - 0.2);
  return `<svg viewBox="0 0 650 216" role="img" aria-label="CNN validation accuracy by epoch"><g font-family="Inter" font-size="13" fill="#38496b">${[0.2, 0.3, 0.4, 0.5].map((t) => `<path d="M55 ${y(t)}h560" stroke="#d7d9e8"/><text x="8" y="${y(t) + 4}">${pct(t, 0)}</text>`).join("")}<polyline points="${cnn.training.epochs.map(({ validation }, i) => [x(i), y(validation)].join(",")).join(" ")}" stroke="#5144c1" stroke-width="3" fill="none"/>${cnn.training.epochs.map(({ validation }, i) => `<circle cx="${x(i)}" cy="${y(validation)}" r="4" fill="#5144c1"/><text text-anchor="middle" x="${x(i)}" y="201">${i + 1}</text>`).join("")}</g></svg>`;
}
const github =
  "https://github.com/mangeshraut712/Real-Time-Face-Emotion-Recognition-System";
const refs = [
  [
    "Goodfellow et al. (2013). Challenges in representation learning. FER2013 competition and benchmark context.",
    "https://arxiv.org/abs/1307.0414",
  ],
  [
    "Sambare, M. FER2013. JPEG distribution used for the experiments.",
    "https://www.kaggle.com/datasets/msambare/fer2013",
  ],
  [
    "Arriaga, Valdenegro-Toro and Plöger (2017). Real-time convolutional neural networks for emotion and gender classification.",
    "https://arxiv.org/abs/1710.07557",
  ],
  [
    "Omar178. Emotion-recognition. October 2019 reference launcher, revision e30a7e8.",
    "https://github.com/omar178/Emotion-recognition/blob/e30a7e802e9ab55e83393e024d9b317d4f465698/real_time_video.py",
  ],
  [
    "OpenCV Zoo. YuNet face detector and example decoding.",
    "https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet",
  ],
  [
    "OpenCV Zoo. Progressive Teacher expression model, inputs and benchmark.",
    "https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/facial_expression_recognition",
  ],
  [
    "Barrett et al. (2019). Emotional expressions reconsidered. Challenges to inferring emotion from human facial movements.",
    "https://doi.org/10.1177/1529100619832930",
  ],
  [
    "Group 38. Archive notes, replay records, aggregate matrices, release and study scripts.",
    github + "/tree/main/docs/study",
  ],
];
const bib = `<div class="bib">${refs.map(([t, url], i) => `<p>[${i + 1}] <a href="${url}">${t}</a></p>`).join("")}</div>`;
const thesis = [],
  paper = [];
function chapter(title, content) {
  thesis.push([title, content]);
}
function article(title, content) {
  paper.push([title, content]);
}
chapter(
  "",
  `<h1>Real Time Face Emotion<br>Recognition System</h1>
<p class="lead">Reconstructing a 2020 engineering project and testing its 2026 browser implementation</p>
${screenshot}
<p><b>Mangesh Raut</b> &nbsp; / &nbsp; Engineering dissertation &nbsp; / &nbsp; December 2026</p>
<p>JSPM RSCOE &nbsp; · &nbsp; Computer Engineering &nbsp; · &nbsp; Group 38 retrospective</p>`,
);
chapter(
  "Abstract and scope",
  `<p class="lead">The browser pipeline classified 163 more test images correctly. Removing detection and alignment reversed the ranking.</p>
<p>The 2019–20 project displayed a webcam image, a detected face and seven expression scores. This study reconstructs the closest documented reference, replays a surviving desktop application and implements paired inference in a browser. The guiding question is whether the newer pipeline agrees more often with the same set of benchmark labels.</p>
<p>With a shared detector, mini-XCEPTION matched 1,716 of 3,589 FER2013 labels. Aligned MobileFaceNet matched 1,879. The 4.54 percentage point difference came with substantial losses on Fear and Angry. When given the full supplied crops directly, the earlier network led by 8.30 points. Two additional classifiers trained locally provided controls with known data handling.</p>
<p>Browser tests established that the camera can run locally and release on stop. A camera test measures execution. It supplies no annotated ground truth. A facial movement can have several meanings in context [7].</p>
<h2>How to read this study</h2>
${table(
  ["Pages", "Evidence"],
  [
    ["3–4", "Historical reconstruction and replay"],
    ["5–6", "Browser design and data preparation"],
    ["7–8", "Training and evaluation protocol"],
    ["9–11", "Results, confusion matrices and failure analysis"],
    ["12–13", "Runtime tests, release and conclusions"],
    ["14", "Sources and reproducibility"],
  ],
)}
<small>Original project by Shriraj Hagawane, Pradip Kakade, Mangesh Raut and Tejas Gosavi, guided by Prof. Dr. Makarand Shahade. This December 2026 retrospective is a new engineering report. It carries no claim of college approval or peer review.</small>`,
);
chapter(
  "What the original project delivered",
  `<p class="lead">The terminal screenshot and output windows give a more precise specification than the broad title of the preliminary report.</p>
<h2>Reconstructing the acceptance test</h2>
<p>Report PDF pages 56–58, printed pages 48–50, show the launcher, input and output. Slide 16 corroborates the display. An operator should be able to open a camera, see a face rectangle and read a ranked expression with seven scores. Neither identity enrollment nor an attendance database is necessary.</p>
<p>The original article discusses recognition techniques, including principal components and graph matching. The executable evidence instead links the demo to Haar detection and a compact convolutional network [3, 4]. The manuscript provides background. Its literature results cannot serve as measurements of this system.</p>
<h2>How the prototypes informed the design</h2>
${table(
  ["Prototype", "Engineering decision"],
  [
    ["Cloud attendance", "Keep capture local and remove account dependencies."],
    [
      "Desktop attendance",
      "Avoid enrollment, identity storage and attendance writes.",
    ],
    [
      "Activity classifier",
      "Keep movement categories separate from expression labels.",
    ],
  ],
)}
<p>The review follows all four main Python files and twenty prototype Python files, including the surrounding web assets. It traces control flow without executing the attendance integrations. Running them could change records or transmit personal photographs.</p>
<h2>Which artifacts carry evidential weight?</h2>
<p>The review index covers 62 report pages, 18 slides, eight paper pages and 36 supporting pages. The dated screenshot establishes the command used. Hashes establish that specific files match. A file edited in 2024 cannot by itself establish its contents in April 2020.</p>`,
);
chapter(
  "Two desktop programs, two claims",
  `<h2>Period reference</h2>
<p>The archived manual is byte-identical to the October 2019 upstream README [4]. Its launcher name matches the report. The October source and the February 2020 revision agree. The archived HDF5 weights match Arriaga’s published checkpoint byte for byte. Together these facts support a reconstruction. The original local launcher and machine environment remain unavailable.</p>
<p>The replay injects two synthetic frames in place of camera reads and intercepts the drawing calls. The pinned launcher runs its original OpenCV and Keras code. Both frames produce a 300-pixel-wide face window and a 300 × 250 score panel. The program issues seven labels each time and releases capture on quit.</p>
<h2>Preserved Tkinter application</h2>
<p>The surviving program uses a 640-pixel width and ranks rectangles by width times height. The older launcher uses (width − x) × (height − y), which can change the ordering. The later application has a separate issue when the subject leaves the frame.</p>
${table(
  ["Replay input", "Leading display", "Canvas items"],
  [
    ["Synthetic portrait 1", "Happy 99.78%", "1"],
    ["Blank frame", "Happy 99.78% retained", "2"],
    ["Synthetic portrait 2", "Happy 48.39%", "3"],
  ],
)}
<p>The blank frame retained the preceding scores. Each update also added a canvas image item. Three frames demonstrate this behavior without establishing a long-run memory growth rate. The new interface clears predictions when the face count changes and reuses its display.</p>
<h2>Compatibility decisions</h2>
<p>TensorFlow 2.13 on the replay Mac rejected the archive’s Keras 2.12 pin. Python 3.11.0, TensorFlow 2.13.0, Keras 2.13.1 and NumPy 1.23.5 ran both programs. The saved trainer expects 48 × 48 inputs scaled to [−1, 1]. The live checkpoint expects 64 × 64 and the launcher divides by 255. Replay follows the launcher.</p>`,
);
chapter(
  "From a camera to two predictions",
  `<p class="lead">One browser worker receives a frame. Both classifiers use the same detection and each applies its own input transformation.</p>
<h2>Capture and detection</h2>
<p>The page accepts a synthetic sample, a user-selected image or video from a consenting operator. A camera frame has a maximum long side of 1,280 pixels. The worker pads and scales it to 320 × 320. YuNet [5] consumes BGR pixels and returns candidate boxes and five landmarks at strides 8, 16 and 32.</p>
<p>Keep candidates with scores of at least 0.75. Suppress overlapping boxes above 0.30 intersection over union. Reject clipped boxes smaller than 24 pixels per side. Exactly one surviving box enables classification. These parameters are engineering choices. A single surviving detection does not establish that the scene contains only one person.</p>
<h2>Why the inputs differ</h2>
${table(
  ["Stage", "mini-XCEPTION", "MobileFaceNet"],
  [
    ["Geometry", "Axis-aligned rectangle", "Landmark alignment"],
    ["Tensor", "64 × 64 × 1", "3 × 112 × 112"],
    ["Intensity", "Grayscale / 255", "RGB / 127.5 − 1"],
    ["Output", "Seven probabilities", "Seven logits, then softmax"],
  ],
)}
<p>The five landmark pairs determine a rotation, uniform scale and translation that minimize squared error to the target points. The transform cannot mirror a face. The worker reorders the modern outputs by indices 0, 1, 2, 3, 5, 6, 4 before comparison. Subtracting the maximum logit before exponentiation improves numerical stability.</p>
<h2>Display and retention</h2>
<p>The worker uses local ONNX weights and WebAssembly. The page ignores obsolete replies after a source change. It keeps at most 300 scored observations in memory. An optional JSON export excludes pixels and filenames. The scores may still be sensitive.</p>`,
);
chapter(
  "A common test set",
  `<p class="lead">The saved project folder contained the FER2013 citation. The 2026 experiments use a separately acquired JPEG release [1, 2].</p>
<p>For each of 35,887 grayscale images (48 × 48), the folder supplies the label. Filename prefixes distinguish PublicTest from PrivateTest inside the same test directory.</p>
${split}
<small>Overlap counts distinct decoded pixel hashes also seen in a higher-priority partition. Conflict counts hashes with more than one label inside that partition. Categories can overlap, so subtracting columns will not recover the retained count.</small>
<h2>Controlling exact duplicates</h2>
<p>First retain all PrivateTest rows. Hash the decoded pixels with SHA-256. Block every matching image from validation and training, then block all validation hashes from training. Within the two development partitions, remove conflicting hashes and keep only the first copy of a duplicate after sorting the paths.</p>
<p>The test set contains 3,572 distinct images and two hashes with conflicting labels. Keeping the original 3,589 rows preserves the evaluation denominator at the expense of some dependence. Compression may change pixel equality across releases.</p>
<h2>What this control leaves unresolved</h2>
<p>A pixel hash cannot connect different frames of the same person or identify near duplicates. The release supplies no participant key for subject-level evaluation. Training histories of the downloaded networks are incomplete. Only the newly fitted baselines have a documented exclusion of exact test matches in this study.</p>
<p>Happy has 879 test rows and Disgust has 55. A model that always returns Happy scores 24.49% accuracy. Reporting all seven recalls helps expose failures on smaller classes.</p>`,
);
chapter(
  "Training two independent baselines",
  `<p>The new training runs use the same filtered 26,912 examples and 3,519 validation images. They answer how two reproducible approaches perform on whole FER crops. They have no role in the live camera path.</p>
<h2>Gradients and a linear classifier</h2>
<p>OpenCV computes histograms of oriented gradients (HOG) with 8 × 8 cells, 16 × 16 blocks, stride 8 and nine orientation bins. Five blocks per axis yield 5 × 5 × 4 × 9 = 900 features. A linear support vector classifier with C = 0.1 fits these descriptors. Validation accuracy reached 45.58%.</p>
<h2>A small convolutional network</h2>
<p>Three blocks contain two 3 × 3 convolutions each at 24, 48 and 96 channels. Batch normalization and ReLU follow each convolution. Pooling halves each dimension and dropout removes 15% of activations during training. The 6 × 6 × 96 output feeds a 128-unit layer with 40% dropout and a seven-logit head.</p>
<p>MLX trained on Apple silicon with seed 38, batch size 128, cross-entropy and AdamW. Learning rate and weight decay both start at 0.001. The rate falls by a factor of 0.3 at epochs 9 and 13. Augmentation uses horizontal flips and reflected translations of up to three pixels per axis.</p>
<h3>Validation accuracy by epoch</h3>
${curve()}
<figcaption>Figure 1. The best score of 50.33% first occurred at epoch 13. Epoch 15 tied it. The save rule requires a strict improvement, so testing used epoch 13.</figcaption>`,
);
chapter(
  "Comparisons and scoring rules",
  `<h2>Experiment A · the deployed worker</h2>
<p>Enlarge each 48-pixel crop to 320 square with bilinear interpolation. Deliver a lossless PNG in memory to the production browser worker. Both branches share YuNet and abstain together when there is no unique usable detection. The comparison includes differences in crop geometry, normalization, training and network design.</p>
<h2>Experiment B · the entire supplied crop</h2>
<p>Bypass the detector. Resize every image directly to 64 square or 112 square and repeat grayscale values across the color channels when required. Neither branch receives landmarks. This stress test examines sensitivity to the crop and alignment assumptions.</p>
<h2>Experiment C · the desktop lineage</h2>
<p>On identical 320-pixel inputs, compare Haar plus largest-area selection against YuNet plus alignment on CPU. A separate reference path uses area interpolation at 300 square and the older rectangle ranking. The period-rule run uses the converted weights for batch evaluation. The direct Python replay on page 4 checks the original Keras path.</p>
<h2>Definitions</h2>
<p>For N images, accuracy equals correct top labels divided by N. Coverage equals the number of scored images divided by N. An abstention contributes to the true class’s false negatives. Recall divides true positives by the number of rows with that label. Class F1 equals 2TP / (2TP + FP + FN). Macro F1 averages all seven values equally.</p>
<h2>Paired uncertainty</h2>
<p>For each test image subtract the earlier correctness indicator from the newer one. Resample these paired differences with replacement 3,000 times using seed 38. The 2.5th and 97.5th percentiles describe image-level variation. Correlated images, multiple comparisons and potential training overlap limit this exploratory interval.</p>`,
);
chapter(
  "The ranking changes with the crop",
  `<p class="lead">The two browser branches returned 3,397 predictions each. Their 192 shared abstentions count as errors.</p>
${scores}
<small>Table 1. All rows use 3,589 PrivateTest images. Coverage measures how often a score was available. Ground-truth rectangles were unavailable for localization evaluation.</small>
<h2>Comparing paired outcomes</h2>
<p>Both browser branches matched 1,311 labels. The earlier one alone matched 405 and the newer one alone matched 568. Neither matched the other 1,305. The difference of 163 correct labels corresponds to 4.54 percentage points, with an exploratory paired interval of +2.90 to +6.21 points.</p>
<p>On the supplied crops, MobileFaceNet fell behind by 8.30 points (−10.20 to −6.46). With separate detectors the newer CPU path gained 23.63 points (+21.84 to +25.33). Haar returned 2,024 scores against 3,397 for YuNet. Charging misses to the end-to-end result explains part of this large gap.</p>
<p>The browser and CPU implementations of the modern path differ by four correct labels in aggregate. Their resampling and inference implementations differ. Aggregate totals cannot identify the cause or how many individual decisions changed.</p>`,
);
chapter(
  "Where the browser models disagree",
  `<p>Each row is a FER2013 label. Columns show the predicted label, with abstentions in the last column. The highlighted diagonal records correct classifications. The two matrices use the same images in the same order.</p>
<h3>mini-XCEPTION with the YuNet rectangle</h3>${matrix(a)}
<h3>MobileFaceNet with five-point alignment</h3>${matrix(b)}
<figcaption>Table 2. Ang. = Angry, Dis. = Disgust, Hap. = Happy, Sur. = Surprise and Neu. = Neutral. Skip indicates that neither classifier received an eligible crop.</figcaption>
<p>For the 594 Sad examples, the modern path returned Neutral 241 times and Sad 183 times. The earlier path predicted Neutral 159 times and Sad 167 times. A modest rise in correct Sad predictions therefore conceals a larger concentration of errors in one adjacent class.</p>`,
);
chapter(
  "What the average hides",
  `<p class="lead">The Surprise class contributed 193 additional correct predictions. That exceeds the net gain across all seven labels.</p>
${recall}
<small>Table 3. Recall includes every row of the class. The last column subtracts the earlier number correct from the newer number correct. Percentages use the unrounded counts.</small>
<h2>Fear and Angry need separate attention</h2>
<p>Both classifiers saw the same eligible images. On Fear, the modern branch correctly labeled only 53 of 528. It returned Neutral 124 times and Surprise 89 times. The 44 abstentions for this class are common to both branches. Detector coverage alone cannot explain the 81 lost correct labels.</p>
<h2>A training result that would be easy to miss</h2>
<p>The new CNN classified 181 more images correctly than HOG and a linear SVM. Yet macro F1 rose by only 0.47 points. The CNN correctly classified zero of the 55 Disgust examples and only 37 of the 491 Angry examples. A checkpoint chosen on overall validation accuracy offers no minimum recall guarantee.</p>
<p>A useful follow-up would compare class-balanced sampling against the current cross-entropy baseline using fresh validation criteria and an untouched final set. Reusing these observed test errors to select a replacement would bias the next comparison.</p>`,
);
chapter(
  "Measuring the live system",
  `<p class="lead">A physical camera produced 1,086 analysis results in 90 seconds. The application released the video stream on stop.</p>
${run}
<small>Table 4. Initial local runs on a Mac with Apple M1 Pro. The physical Chrome track measured 960 × 1,707. A canvas supplied 960 × 640 frames to Chromium. P95 is the 95th percentile of the worker’s reported processing time.</small>
<h2>Protocol and interpretation</h2>
<p>The runner waits for a successful sample and then a first live response. It counts worker responses during a timed window, stops the stream and checks both its inactive state and the interface status. It permits only local GET requests. The two runs recorded zero unexpected requests and saved no camera imagery.</p>
<p>The application targets an 80 ms interval between analysis starts. The observed rates approach the 12.5 per second cap. They are distinct from the display refresh rate. Worker timing excludes initial model loading, capture and display. A response can include an abstention. Measuring every response avoids counting only easy classifications.</p>
<p>Browser versions, image dimensions, scene content and concurrent workloads differ. These trials establish functional endurance over the stated periods. They cannot predict battery life, all-day stability, timing on other devices or expression accuracy on live video.</p>
<h2>Regression checks</h2>
<p>Automated browser tests cover simulated video, a denied or late permission request, synthetic images, blank and multi-face inputs, exports and layout. The initial synthetic pilot used eight positive inputs. Haar missed the two rotations. YuNet found all eight. Generated samples have no independent expression labels.</p>`,
);
chapter(
  "Release decisions and conclusions",
  `<h2>What changed between 2020 and 2026?</h2>
<p>The original project already used machine learning. The 2026 development process added generative coding assistance for tracing the archive, implementing the application, running experiments and preparing this report. Generated portraits support a camera-free demonstration. All live predictions come from local models. No OpenAI account or model service is needed to run the app.</p>
<p>The years differ in hardware, software, training data, tools and team context. There are no matched engineering time logs. This comparison can quantify the behavior of two inference paths. It cannot attribute the observed gain or any development time saving to coding assistance.</p>
<h2>Release procedure</h2>
<p>Build the TypeScript application using the locked Node dependencies. Serve the complete distribution on localhost or HTTPS, retaining the weights, runtime, fonts and licenses. Test both samples, the comparison switch, benchmark table, stop and export before replacing an existing deployment. Keep the previous complete distribution available for rollback.</p>
<p>Only the static browser bundle belongs on a host. Training data, attendance records, private reports and the Python reference service stay outside the distribution. An operator can demonstrate both models entirely with the generated portraits.</p>
<h2>Decision and limits</h2>
<p>Retain the two pretrained branches in the teaching application. The older branch provides a defensible point of comparison, and the newer one offers better aggregate accuracy under the shared browser protocol. Neither branch supports judgments about identity, wellbeing, attendance, recruitment or student performance.</p>
<p>The next research question concerns people outside this benchmark. A study would require consented video, independently annotated visible actions, subjects separated across splits and paired uncertainty by participant. It should stratify pose, device and lighting, and record missed detections alongside classification errors.</p>`,
);
chapter(
  "Sources and reproducibility",
  `<p>The links below identify the technical references, model sources and experiment records. The repository retains aggregate data and commands so a reader can check each table without opening a camera.</p>
${bib}
<h2>Where to verify a claim</h2>
${table(
  ["Claim", "Evidence in docs/study"],
  [
    ["Historical scope", "archive-review.md and source-review.md"],
    ["Runtime behavior", "reference.json and desktop.json"],
    ["Paired results", "browser.json and evaluation.json"],
    ["Period scoring rule", "historical.json"],
    ["New training runs", "cnn.json and hog.json"],
    ["Camera observations", "camera.json and endurance.json"],
  ],
)}
<small>Run instructions, model hashes and links to the original paper accompany the <a href="${github}">project repository</a>. The private 2020 archive remains separate. Dates on the supporting materials describe their own revisions.</small>`,
);
article(
  "When face preprocessing reverses a classifier ranking on FER2013",
  `<p><b>Mangesh Raut</b> &nbsp; · &nbsp; Group 38 project retrospective &nbsp; · &nbsp; December 2026<br>Computer Engineering, JSPM RSCOE &nbsp; · &nbsp; Research manuscript</p>
<h2>Abstract</h2>
<p>We evaluated two expression classification paths from a reconstructed engineering project on 3,589 FER2013 test images. Both browser paths used the same YuNet detection. A rectangular grayscale crop with mini-XCEPTION reached 47.81% accuracy. A landmark-aligned input with MobileFaceNet reached 52.35%. The paired difference was +4.54 percentage points (95% image bootstrap interval +2.90 to +6.21). Directly resizing the entire supplied crop reversed the ranking, with 53.97% and 45.67% respectively. Surprise accounted for 193 additional correct classifications in the browser while Fear lost 81. These findings show how evaluation geometry and class composition affect a deployment comparison. They measure agreement with benchmark labels and provide no evidence about a person’s internal state.</p>
<small>Keywords &nbsp; Facial expression classification, FER2013, alignment, paired evaluation, WebAssembly</small>
<h2>1 &nbsp; Research question</h2>
<p>A 2019–20 webcam project displayed seven expression scores using a local neural network [3, 4, 8]. Its retrospective reconstruction permits a paired comparison with a newer implementation. Published model scores use different data and preprocessing [3, 6]. Subtracting those scores would confound model and benchmark changes.</p>
<p>We ask whether the aligned pipeline improves accuracy when the detector is shared and whether the ordering survives the removal of detection and alignment. A third experiment varies the detector as part of a full system change. Two classifiers fitted from scratch give reference points with known development splits.</p>
<h2>2 &nbsp; Data</h2>
<p>The JPEG distribution of FER2013 [1, 2] supplies 48 × 48 grayscale images. We recovered partition names from filename prefixes. We retained every PrivateTest row and used decoded pixel hashes to exclude overlap from development partitions. We removed within-partition duplicates and label conflicts from training and validation. The resulting counts were 26,912 for training, 3,519 for validation and 3,589 for testing.</p>`,
);
article(
  "Methods and paired results",
  `<h2>3 &nbsp; Experimental design</h2>
<p>For the deployed comparison, bilinear interpolation enlarged each image to 320 square. The browser worker used YuNet [5] at a 0.75 score threshold with 0.30 overlap suppression. Exactly one usable detection enabled a 64-square grayscale crop scaled to [0, 1] for mini-XCEPTION and a five-landmark similarity transform to 112 square for MobileFaceNet [6]. The modern network used three channels scaled to [−1, 1]. Grayscale replication adds no color information.</p>
<p>The direct-crop experiment resized the full image to each input shape without landmarks. Separate CPU pipelines used a largest-area Haar rectangle and a YuNet-aligned input respectively. A further historical reconstruction retained the period launcher’s 300-pixel resize and box ordering. All pretrained batch runs used ONNX weights. The two new controls used HOG descriptors with a linear SVM and a six-convolution network trained for 15 epochs with AdamW. The first peak in validation accuracy selected epoch 13.</p>
<h2>4 &nbsp; Results on PrivateTest</h2>
${scores}
<figcaption>Table 1. Coverage is the share with a prediction. An abstention counts as incorrect and contributes a false negative to the true class. Macro F1 averages seven class F1 scores equally.</figcaption>
<p>Of 3,589 browser trials, both networks were correct on 1,311. Only mini-XCEPTION matched 405 labels and only MobileFaceNet matched 568. The shared detector prevented scoring on 192 images. The net difference was 163 additional matches. In contrast, the full-crop comparison favored mini-XCEPTION by 298 matches. Separate CPU pipelines differed in both coverage and classification, so their larger gap cannot be attributed to classification alone.</p>`,
);
article(
  "Class errors and interpretation",
  `<h2>5 &nbsp; Paired uncertainty</h2>
<p>We subtracted earlier correctness from newer correctness for each input. With seed 38, 3,000 bootstrap resamples of these paired differences gave percentile intervals of +2.90 to +6.21 percentage points for the browser, −10.20 to −6.46 for direct crops and +21.84 to +25.33 for the separate CPU paths. These intervals describe image-level variation under each protocol.</p>
${recall}
<figcaption>Table 2. Per-class recall in the shared browser experiment. Net correct counts additional matches by MobileFaceNet relative to mini-XCEPTION.</figcaption>
<h2>6 &nbsp; Error analysis</h2>
<p>The improvement for Surprise exceeded the total gain. Excluding Surprise in a descriptive sensitivity calculation leaves 30 fewer correct classifications across 3,173 images. On Fear, the aligned model returned Neutral 124 times and correctly returned Fear only 53 times. This pattern merits targeted investigation before applying the method to a different mixture of expressions.</p>
<p>The newly trained CNN exceeded the SVM by 181 correct labels yet missed every Disgust example. A difference of only 0.47 points in macro F1 illustrates why a single accuracy figure gives an incomplete picture of the training outcome.</p>
<h2>7 &nbsp; Threats to validity</h2>
<p>There are 3,572 distinct decoded images in the 3,589 test rows. Two hashes occur with conflicting labels. Participant identifiers and complete training records for the pretrained weights are unavailable. Exact filtering cannot guarantee subject independence. Changing preprocessing also changes the distribution of inputs that reach each network. This design cannot isolate the causal effect of alignment, architecture or coding assistance.</p>`,
);
article(
  "Deployment and conclusion",
  `<h2>8 &nbsp; Local execution</h2>
<p>The browser uses a worker with ONNX Runtime Web and local models. It clears predictions on ambiguous detections. A physical camera and a canvas stream provided separate checks of the deployed behavior. Worker responses include cases where classification was withheld.</p>
${run}
<figcaption>Table 3. Initial functional checks on Apple M1 Pro. Worker times exclude capture and rendering. Browser versions and source dimensions differed. Both tracks stopped correctly.</figcaption>
<h2>9 &nbsp; Conclusion</h2>
<p>The aligned pipeline achieved higher accuracy under the shared detector. The earlier network performed better on direct crops. Reports should preserve input geometry, missing predictions and class-level results alongside accuracy. Generalization to video requires new participant-separated observations. Neither the dataset nor the camera test validates judgments about emotion in context [7].</p>
<h2>Availability and disclosure</h2>
<p>Aggregate matrices, training traces, code and replay instructions are available in the repository [8]. The project used Codex for development and drafting. Generated demonstration portraits were excluded from the labeled comparison. This manuscript has not undergone peer review.</p>
<h2>References</h2>${bib}`,
);
const browser = await chromium.launch();
try {
  for (const [name, pages] of [
    ["dissertation", thesis],
    ["paper", paper],
  ]) {
    const page = await browser.newPage();
    await page.emulateMedia({ media: "print" });
    await page.setContent(
      `<!doctype html><html lang="en"><meta charset="utf-8"><title>${name === "paper" ? pages[0][0] : "Real Time Face Emotion Recognition System · Engineering dissertation"}</title><style>${css}</style><body class="${name}">${pages.map(([title, text], i) => `<section class="${title ? "" : "cover"}"><header><span>Expression Lab &nbsp; / &nbsp; ${name === "paper" ? "Research manuscript" : "Engineering dissertation"}</span><span>December 2026</span></header><main>${title ? `<h1>${title}</h1>` : ""}${text}</main><footer><span>JSPM RSCOE &nbsp; / &nbsp; Group 38</span><span>${i + 1} &nbsp; / &nbsp; ${pages.length}</span></footer></section>`).join("")}</body></html>`,
    );
    const gaps = await page.evaluate(async () => {
      await document.fonts.ready;
      return [...document.querySelectorAll("section")].map((s) =>
        Math.floor(
          s.querySelector("footer").getBoundingClientRect().top -
            s.querySelector("main").getBoundingClientRect().bottom,
        ),
      );
    });
    console.log(name, gaps);
    if (gaps.some((n) => n < 12))
      throw Error("Insufficient space above footer");
    await page.pdf({
      path: `docs/study/${name}.pdf`,
      preferCSSPageSize: true,
      printBackground: true,
      tagged: true,
      outline: true,
    });
    await page.close();
  }
} finally {
  await browser.close();
}
