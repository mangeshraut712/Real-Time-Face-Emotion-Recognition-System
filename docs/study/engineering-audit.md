# Group 38 engineering review · December 2026

**Question.** How does the submitted classifier compare with a newer one when both see the same detected face? How much of the result depends on the crop or on a small change to the input?

[Run the experiment](https://mangeshraut712.github.io/Real-Time-Face-Emotion-Recognition-System/#experiment) · [Numerical results](../../README.md#test-results) · [Reproduce the study](README.md)

## What came from each project?

| Source | What the browser edition uses | How to check |
|---|---|---|
| BE-B 38 Code and Manual(Read Me) | The archived mini-XCEPTION weights, seven labels and grayscale inference convention. The checkpoint matches the pretrained Arriaga model. We converted the weights to ONNX. The archived Haar cascade remains in the Python comparison. | [Source hashes](../engineering.md) · [Converter](../../scripts/convert_models.py) |
| Manual, report, paper and slides | The report and manual establish the two-window desktop workflow. The April 2020 launcher is missing. The reconstruction uses the matching period upstream example. We replayed the surviving 2024 Tkinter program separately. | [Document review](archive-review.md) · [Source review](source-review.md) · [Desktop replay](../../scripts/replay_archive.py) |
| Two attendance prototypes | Reviewed statically. We excluded identification, enrollment, database writes, remote face services and private records. Neither program runs in the lab. | [Prototype inventory](source-review.md) |
| Human activity prototype | Adapted its 16-frame window concept. The new implementation compares up to 16 consecutive pairs of score vectors, counts matching winners and counts adjacent winner changes per model. A missed detection breaks the sequence. It retains no video clip. | [Window update](../../lab/src/main.ts) · [Statistics](../../lab/src/experiment.ts) |
| 2026 work | New TypeScript interface, worker, preprocessing, paired evaluation, privacy controls, occlusion experiment and tests. Codex assisted development. OpenAI image generation supplied the two demos. The historical Python launchers run separately from the web code. | [Browser sources](../../lab/src/) · [Evaluation scripts](../../scripts/) |

The web app uses ONNX Runtime Web, WebAssembly, Lucide icons, YuNet and Progressive Teacher MobileFaceNet. See [dependencies](../../package.json) and [model notices](../../lab/public/weights/NOTICE.txt). The two **separately trained** controls use HOG with a linear SVM and a six-convolution CNN. They run offline and are excluded from the live comparison. The comparison cannot measure the effect of AI assistance on development time or accuracy. Data, models, preprocessing and implementation also changed.

## Occlusion experiment

1. Open **Demo 2** and choose **Explore heatmaps**. The browser detects a single face and scores the unmodified image. It keeps the box and five landmarks fixed for the entire scan.
2. The [worker](../../lab/src/inference.worker.ts) covers one quarter of the box width and height with gray (`#808080`). Each mask hides 6.25% of the box area. Nine positions per axis run from 0 to 0.75 in steps of 0.09375 relative to the box. The scan starts at the top left and moves across each row. Each trial starts with the original pixels.
3. For each model and label, the displayed change in percentage points is `100 × (masked score − baseline score)`. Red means a decrease and teal means an increase. Both [maps](../../lab/src/heatmap.ts) use the same maximum absolute change for the selected label. Opacity raises the normalized magnitude to the power 0.55 to make smaller effects visible.
4. Choose **Happy → Largest change**. Move the mask with the pointer or focus the first image and use arrow keys. **Next label flip** jumps to a mask that changed either model’s winning class relative to the unmasked image. **Export data** saves all seven scores for both models and the relative mask positions.

| Demo 2 · mask 62 of 81 | Happy before | Happy after | Winning label before → after | Masks changing the winner across the scan |
|---|---:|---:|---|---:|
| mini-XCEPTION | 12.23% | 0.17% | Neutral → Neutral | 35/81 |
| MobileFaceNet | 98.04% | 5.51% | Happy → Neutral | 6/81 |

[Download the reference run](occlusion-demo.json). Mask 62 is row 7, column 8 using one-based numbering. The gray rectangle introduces an artificial edge. A different fill, size or portrait can change the ranking. The overlapping masks are dependent observations on one synthetic image. They measure sensitivity to this intervention and cannot establish model accuracy, causal anatomy or anyone’s emotional state. The method follows the occlusion approach described by [Zeiler and Fergus](https://arxiv.org/abs/1311.2901).

## Design and acceptance tests

```mermaid
sequenceDiagram
    actor Visitor
    participant UI as Browser UI
    participant W as Inference worker
    participant M as ONNX Runtime Web
    Visitor->>UI: Choose demo, file or camera
    UI->>W: Transfer frame
    W->>M: Locate faces with YuNet
    M-->>W: Boxes and landmarks
    alt Exactly one usable face
        W->>M: Classify grayscale crop and aligned RGB
        M-->>W: Two seven-class vectors
        W-->>UI: Return paired scores
    else Zero or multiple faces
        W-->>UI: Return count and clear current result
    end
    opt Explore a snapshot
        UI->>UI: Freeze input and stop active camera
        UI->>W: Start a separate worker with snapshot
        W->>M: Detect once and establish baseline
        alt One usable face
            loop 81 masks
                W->>M: Score both variants with fixed geometry
                W-->>UI: Return a pair of vectors
            end
        else Unusable snapshot
            W-->>UI: Ask for another frame
        end
        UI->>UI: On close discard preview and stop any scan
    end
```

```mermaid
stateDiagram-v2
    [*] --> Demo
    Demo --> Image: Choose file
    Image --> Demo: Reset
    Demo --> Camera: Grant permission
    Image --> Camera: Grant permission
    Camera --> Stopped: Stop or hide tab
    Camera --> Stopped: Freeze for experiment
    Stopped --> Camera: Restart and grant permission
    Stopped --> Demo: Reset
```

The diagram shows common input transitions. The experiment is a modal overlay. Closing it leaves a frozen camera stopped. An uploaded source remains available in the main view until the visitor changes the source.

| Requirement | Acceptance condition | Evidence |
|---|---|---|
| Comparable inference | One usable detection yields two normalized seven-class vectors. Blank and group inputs clear current scores. | [Browser tests](../../lab/tests/app.spec.ts) |
| Consent and cleanup | Denial is recoverable. Reset cancels a pending camera request. Freeze ends the stream. Closing clears the experiment canvas. | [Browser tests](../../lab/tests/app.spec.ts) · [Hardware trial](physical.json) |
| Reproducible explanation | All 81 masks stay inside the box. Both models use identical offsets. The strongest change and label flips agree with the exported vectors. | [Geometry and score tests](../../lab/tests/experiment.test.mjs) · [Demo export](occlusion-demo.json) |
| Reproducible comparison | Include missed detections in the denominator. Report coverage, accuracy, macro F1 and class recall on the same 3,589 examples. | [Browser results](browser.json) · [CPU results](evaluation.json) |
| Deployment | Serve the compiled app, models and licenses over HTTPS. Verify desktop and mobile layouts and same-origin model loading. | [Runbook](../runbook.md) · [CI](../../.github/workflows/ci.yml) |

## Academic requirements and limits

The reference is the SPPU B.E. Computer Engineering 2015 course syllabus hosted by JSPM RSCOE. This is a retrospective engineering review. A department-specific rubric, current AI-use policy and examiner decision would be needed for a formal submission assessment.

| Guidance | Available evidence | Still unverified |
|---|---|---|
| [Stage I, page 41](https://www.jspmrscoe.edu.in/NAAC_CY_II_SSR_Docs/Criteria-1/1.3.3/Comp-SPPU_BE_2015Course_Syllabus.pdf#page=41) | [Dissertation](dissertation.pdf), literature review, problem statement, design, requirements above and [presentation](defense.pptx). The earlier report included identity and enrollment diagrams outside the scope of the working classifier. The diagrams here describe the released system. | Acceptance of the requirements specification, certified progress report, review panel assessment and departmental sign-off |
| [Stage II, page 79](https://www.jspmrscoe.edu.in/NAAC_CY_II_SSR_Docs/Criteria-1/1.3.3/Comp-SPPU_BE_2015Course_Syllabus.pdf#page=79) | [Installation and practical](../runbook.md), implementation, UML diagrams, tests, parameter comparisons, validation, interpretation, [report](dissertation.pdf) and [viva guide](viva.md) | Prescribed project workbook, guide and department or institute head certification, final assessment and any local originality or AI disclosure requirements |

These syllabus sections do not state a blanket ban on software libraries. They do not establish permission to use generative AI in a particular assessment. The public documentation credits the original team, external models, software and AI assistance. The available files do not establish institutional approval of the 2026 edition.
