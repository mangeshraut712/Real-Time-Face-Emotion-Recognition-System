# Viva and demonstration guide

Use the [11-slide presentation](defense.pptx) with its speaker notes. Allow eight minutes plus questions. Open the built app on localhost, load both samples and keep the [results](dissertation.pdf) open to pages 9–11. The generated samples cover the complete comparison without involving anyone in the room.

## Opening

“In 2020 our project drew a face box and seven expression scores on a webcam feed. Six years later I wanted to know what improved when the same task moved into a browser. I tested the original weights and a newer model on the same 3,589 images. The result depends on how the face reaches the model.”

## Live sequence

| Time | Action | Point to make |
|---|---|---|
| 0–1 min | Show slides 1–2 and the archive review. | Separate the historical launcher, later desktop source and current worker. |
| 1–2 min | Open Compare models and advance to Demo 2. | One generated portrait can produce two different leading labels. No true emotion is known. |
| 2–3 min | Toggle the overlay and show the landmarks. | Both use the same detection. Only one branch aligns the face. |
| 3–4 min | Open Project notes. Select the browser and supplied-crop experiments. | Read out the ranking reversal. State the denominator and how misses count. |
| 4–5 min | Return to the browser results. Compare Fear and Surprise. | One class contributes more gains than the overall increase. |
| 5–6 min | Select the new training runs. | Explain exact duplicate filtering, validation selection and zero Disgust recall. |
| 6–7 min | With consent, start the camera, turn away and stop. Otherwise use slide 10. | Show cleared results and confirm capture stops. Use a synthetic sample for export. |
| 7–8 min | Show slide 11. | State the limits and propose participant-separated video evaluation. |

If camera access fails, check localhost or HTTPS, the browser permission and the operating system camera setting. Continue with the bundled portraits. A downloaded bundle must be served over HTTP. The [runbook](../runbook.md) covers launch and rollback.

## Questions on the original project

**1. What did you recover from 2020?**
The dated terminal screenshot, two-window output, manual and pretrained HDF5 checkpoint. The saved Tkinter program was edited in 2024. The matching period launcher is a reconstruction reference.

**2. Why call the earlier model pretrained?**
Its SHA-256 matches the public Arriaga artifact. A filename or a later training log cannot establish who trained those bytes.

**3. Why did you adjust Keras?**
The saved Keras 2.12 and TensorFlow 2.13 requirements conflict on the replay machine. The initial replay used Keras 2.13.1. We then verified both launchers with Keras 3.16.0 and TensorFlow 2.20.0. The displayed scores matched. The April environment is unknown.

**4. What did replay reveal?**
The preserved desktop program showed the previous scores on a blank frame. Its canvas item count rose from one to three. The new program clears the current prediction when a usable face disappears.

**5. What did the other prototypes contribute?**
They clarified the boundary between detecting a face, identifying a person, marking attendance and classifying an activity. The new app needs no name, enrollment or attendance table.

## Questions on design

**6. Why a browser worker?**
A remote Python camera service would see its host’s device. A browser acquires the viewer’s stream with permission and keeps inference work off the UI thread.

**7. What do detection and classification each return?**
YuNet gives coordinates, confidence and five points. The classifiers assign scores to seven categories. A high detection score says little about a particular expression label.

**8. What does alignment do?**
A similarity transform estimates translation, rotation and uniform scale from corresponding landmarks. It cannot restore an occluded feature or create color from a grayscale input.

**9. Why convert the old model to ONNX?**
It allows the browser to run both networks with one runtime. The conversion checks compare numeric outputs on shared inputs. The historical replay also loads the original Keras file.

**10. Can 98% Happy be interpreted as 98% certainty?**
Softmax gives a normalized model score. The study did not calibrate it against independent observations. Facial appearance alone cannot establish how a person feels.

## Questions on evidence

**11. Why use one detector in the browser?**
It equalizes face availability. Geometry and network differences still remain. A second CPU experiment changes the detector to measure whole-pipeline behavior.

**12. How did you calculate the improvement?**
Subtract the 405 earlier-only matches from the 568 newer-only matches. Divide 163 by 3,589 and multiply by 100. The result is 4.54 percentage points.

**13. Why include 192 abstentions?**
A user expecting a prediction also experiences the missing outputs. Scoring only successful detections would silently change the population. Coverage is 3,397 divided by 3,589.

**14. Why is 66% in the original documentation different?**
The published number belongs to a separate protocol. This experiment uses a JPEG distribution, specific normalization and, in some tests, a second detection step on a tight crop.

**15. Which model wins?**
With shared YuNet, the aligned branch scores 52.35% versus 47.81%. Direct resizing favors the older network 53.97% versus 45.67%. The correct answer specifies how the inputs were prepared.

**16. What does macro F1 add?**
It gives each class equal weight after combining precision and recall. The new CNN reached 50.60% accuracy but only 37.39% macro F1. It missed all 55 Disgust labels.

**17. Why a paired bootstrap?**
Each image produces two related outcomes. Resampling their difference preserves the pairing. The interval cannot account for repeated participants without subject identifiers.

**18. How did you prevent leakage?**
Exact decoded test matches were excluded from new training and validation. Conflicting duplicates were also removed from development data. This cannot establish person separation or audit all pretraining data.

**19. Why did you keep epoch 13?**
Epochs 13 and 15 both reached 50.33% validation accuracy. The save condition uses a strict improvement, which kept the first best checkpoint.

**20. How would you test whether the gain depends on class mix?**
Surprise contributed 193 extra correct labels against 163 overall. Excluding it descriptively leaves 30 fewer correct out of 3,173. A new study should specify weighting before opening the test set.

## Questions on deployment and AI assistance

**21. How fast is it?**
The initial physical run averaged 12.06 worker responses per second. The repeat averaged 12.17. The app aims for about 12.5. These numbers include abstentions and exclude display refresh.

**22. What leaves the device?**
The normal application downloads local assets from its host. Pixel processing happens in the tab. An operator may export recent scores and timings. Protect the exported file.

**23. Is this an AI versus non-AI experiment?**
Both systems use machine learning. The difference in development practice is generative coding assistance. Codex assisted implementation, research, tests and writing. There is no controlled measurement of developer productivity.

**24. What would justify broader conclusions?**
A new consented video collection, independent visible-expression annotations, device and lighting diversity, participant-separated evaluation and error analysis by class. Benchmark predictions should never determine a person’s grade, employment or medical treatment.

## Closing

“The browser implementation improved agreement with these labels under a shared detector. The most useful finding is where that conclusion breaks down. Direct crops reverse the ranking, and the overall gain hides a large loss on Fear. Those are the conditions the next experiment must address.”
