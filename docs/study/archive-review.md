# Evidence review of the 2019–20 submission

The index uses PDF page numbers starting at the first physical page. In the report, subtract eight after the front matter to recover printed numbering. The report, final presentation and manuscript contribute 88 pages. The two supporting prototype PDFs contribute 36 more. The archive remains private, apart from the [paper already present in the repository](../research_paper.pdf).

## Final report

| Page | Finding and use in the reconstruction |
|---:|---|
|1|The cover calls this a preliminary face recognition report for computer engineering in 2019–20. The final slides give the more specific expression title.|
|2|The certificate identifies the college and project context. It establishes no later approval for the 2026 study.|
|3|The acknowledgements establish student and guide roles. Preserve team attribution.|
|4|The abstract mixes identity, facial features and expression. Separate those targets experimentally.|
|5|The contents map introduction, related work and requirements.|
|6|The design and planning contents distinguish proposed architecture from implementation.|
|7|The results and appendix contents locate the actual demonstration late in the report.|
|8|The figure and table lists identify execution, input and output as the results evidence.|
|9|The introduction distinguishes locating a face from matching a person. Preserve the locator.|
|10|Preprocessing, classification and localization appear in the diagram. The saved inference path contains no identity database.|
|11|The objective includes a live PC camera and lists image quality, scale and angle limitations. Use these as stress cases. Fatigue and review authenticity lack validation.|
|12|The historical survey leads into landmark graph matching. No graph matcher appears in the saved video program.|
|13|The graph illustration and PCA discussion concern feature representation. They supply background only.|
|14|The cascade section shows edge, line and rectangle features. The saved XML confirms use of a cascade.|
|15|The four-member assumption and vague accuracy goal need explicit denominators and a frozen test set.|
|16|Caption generation appears among requirements. The demonstration has seven labels, with no captioning module. Retain responsiveness and reliability goals.|
|17|Access roles, software and hardware assumptions describe a larger design. The local browser handles no enrolled users.|
|18|The acquisition, segmentation and representation diagram motivates separate stages and checks.|
|19|The training/evaluation branch distinguishes learned features and recognition. Measure inference separately from training.|
|20|Mean images and centered matrices begin an eigenface formulation for matching people.|
|21|The covariance, eigenvectors and distance decision finish the eigenface method. No saved eigenbasis accompanies the app.|
|22|The data flow includes eye validation, crop and rotation. The new aligner uses five points and a similarity transform.|
|23|The use-case actors concern enrollment and records. Exclude those tasks from a single-person expression demo.|
|24|The activity diagram matches a face and raises an alert. A visible expression does not justify an alert.|
|25|The class diagram models profiles, administrators and security personnel. There is no need for these records in the release.|
|26|The sequence diagram describes interactions beyond the shown webcam output. The new runtime stays in the current browser tab.|
|27|The estimate, Windows assumptions, COCOMO discussion and risks form a project plan. Page 56 provides the actual platform evidence.|
|28|Scope, personnel, schedule and technical risks receive qualitative levels. The new build checks reproducibility separately.|
|29|Mitigation and monitoring ideas translate into regression tests and versioned release artifacts.|
|30|Task durations describe planned work. They do not support claims about coding hours saved.|
|31|The timeline and organization diagram corroborate four students and a guide.|
|32|Face detection splits into still and live inputs. Both paths are testable in the browser.|
|33|Static detection methods discuss windows and patches. A detector miss must remain visible in reported metrics.|
|34|Frontal frames and real-time detection motivate the webcam test on a separate stream.|
|35|Motion subtraction and head-shape assumptions describe alternative methods. The released implementation detects each frame independently.|
|36|Intensity maps motivate the dim-light control.|
|37|The template and scanned examples motivate a no-face control.|
|38|Mouth, nose and eye figures anticipate landmarks. The older Haar crop makes no explicit five-point alignment.|
|39|Geometric recognition uses facial distances for identity. The deployed classifiers learn expression features.|
|40|Templates and geometric feature weaknesses highlight pose dependence.|
|41|Frontal-view and static-image assumptions limit transfer to a moving camera.|
|42|The outlined deformable-template and PCA approach differs from the preserved inference script. Report both evidence sources.|
|43|The face-space illustration and pose, lighting and occlusion difficulties motivate a separate test for rotation.|
|44|Similar appearance across people is an identity issue. The current system makes no identity prediction.|
|45|The candidate coordinates and best heuristic locations carry no seven-class ground truth.|
|46|Reconstruction thresholds and pose-invariance concepts concern detection and verification. Test rather than assume invariance.|
|47|Digital image processing definitions establish acquisition and preprocessing vocabulary.|
|48|Low-, mid- and high-level image processing are background for the implementation stages.|
|49|The acquisition, processing, storage and display diagram motivates a deliberate retention policy.|
|50|The image-format survey is broader than the JPEG, PNG and WebP inputs tested in the browser.|
|51|TensorFlow and Keras are named, without an exact reproducible version lock.|
|52|HTML and the eigenface algorithm appear together. The historical screenshot is a Python demonstration.|
|53|Mean face and eigenface distances classify known and unknown images. They do not produce the displayed seven-score vector.|
|54|Testing purpose and scope emphasize expected operation. Convert these into observable acceptance criteria.|
|55|The test plan mentions levels, GUI tests and validation. It supplies no labeled per-class confusion matrix.|
|56|The macOS terminal shows Python running real_time_video.py on 21 April 2020 with a TensorFlow backend. The current local file has a different name.|
|57|The input screenshot shows one face with a box and a label in the your_face window.|
|58|The Probabilities window shows seven labeled bars. The Happy value is a single model output, not dataset accuracy.|
|59|The conclusion discusses recognition accuracy, PCA and pose. These claims cannot serve as expression benchmarks.|
|60|The complexity appendix introduces P and NP. It gives no timing measurement of the demo.|
|61|NP-hard and NP-complete definitions supply no reduction for this application.|
|62|The reference list mixes sources. The 2026 study uses traceable model files and primary documentation for quantitative claims.|

## Final presentation

| Slide | Interpretation |
|---:|---|
|1|Use the final title Real Time Face Emotion Recognition System.|
|2|Group 38B, four contributors and guide establish attribution.|
|3|The outline connects design, approaches, output and applications.|
|4|The introduction names PCA and cascading. Check those against executable code.|
|5|The aim sets the two stages of finding a face and classifying its expression.|
|6|The knowledge-base architecture is a general image-processing model.|
|7|The four-step flow ends at a visible result. Keep a camera-free demonstration.|
|8|The survey lists three alternative families.|
|9|Elastic bunch matching uses a graph of regions. No such matcher is required for the recovered checkpoint.|
|10|Photomorphic matching depends on templates and illumination.|
|11|PCA and eigenfaces summarize projection methods.|
|12|The cascade slide links features to fast detection.|
|13|Rectangular edge, line and four-region diagrams explain Haar features.|
|14|Positive and negative examples refer to face presence. Expression labels are a different target.|
|15|Attendance, medical and gaming uses are proposals. The rebuild excludes consequential decision making.|
|16|Separate camera and probabilities windows establish the historical user interface.|
|17|The conclusion lists methods more broadly than the executable supports.|
|18|The closing slide adds no further experimental evidence.|

## First paper

| Page | Interpretation |
|---:|---|
|1|The byline, abstract and architecture introduce a survey. Placeholder publication fields do not prove acceptance.|
|2|The training and deployment diagram separates model building from use.|
|3|Detection through matching to face ID describes an identity pipeline and introduces graph matching.|
|4|Feature comparison and photomorphic methods depend on view and appearance.|
|5|Pose variation and principal components motivate controlled perturbations.|
|6|Eigenface examples and Haar rectangles put two approaches side by side.|
|7|The conclusion and first references do not supply an independently labeled expression test.|
|8|Remaining bibliography and publisher placeholders leave formal publication status open.|

## Prototype attachments

The 19-page AutoAttendace presentation covers (1) title, (2) staff time, (3) alternatives, (4) RFID, (5) fingerprint storage, (6) recognition, (7) constraints, (8) convenience, (9) enrollment and spreadsheets, (10) Python 2.7 and service stack, (11) video, (12) recognition claims, (13) automation, (14) cost comparison, (15) projected price, (16) hardware and internet, (17) educational use, (18) references and (19) closing. Its roll-call claims do not measure expression quality.

The 17-page face.pdf in the activity folder is a PyImageSearch resource guide. Pages cover (1) title, (2) sharing, (3) introduction, (4) packages, (5) tutorials, (6) deep learning and face applications, (7) video, text and search, (8) Raspberry Pi and interviews, (9) community topics, (10) books, (11) courses, (12) beginner material, (13) course selection, (14) reader opinions, (15) conferences, (16) contact and (17) promotion. It supplies no action network or FER test results.
