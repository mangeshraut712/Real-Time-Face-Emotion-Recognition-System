# Code and manual review

This index groups contiguous line ranges by function. It covers the four main Python files, the 20 Python files in three prototypes and the developer-site sources. The prototype review follows code paths statically. Executing the attendance programs would update private records, recreate crop folders or send faces to remote services. None of those operations belongs in the expression experiment. No private image, account configuration, attendance row or service credential accompanies this review.

## Which version is the historical baseline?

1. Printed page 48 of the report shows the April 2020 command. The local README and the [October 2019 upstream README](https://github.com/omar178/Emotion-recognition/blob/e30a7e802e9ab55e83393e024d9b317d4f465698/README.md) have identical SHA-256 hashes beginning 1bb7d26010ae. Both name real_time_video.py. The saved instructions also quote 66% from a separate evaluation.
2. The [period launcher](https://github.com/omar178/Emotion-recognition/blob/e30a7e802e9ab55e83393e024d9b317d4f465698/real_time_video.py) is identical in October 2019 and the February 2020 revision 42256823. It opens separate windows named your_face and Probabilities, matching the report. Its 300-pixel resize and unusual box ordering are part of that reference. The hash match on the manual cannot establish the exact local Python file used in April.
3. The saved June 2024 Python files use a Tkinter interface, 640-pixel frames and true area ordering. The environment notes identify Python 3.11.0. They also contain DeepFace documentation for version 0.0.92. That package does not appear in the saved webcam script.
4. The saved requirements pin Keras 2.12.0 and TensorFlow 2.13.0. A clean resolver rejected those pins together. The Mac TensorFlow dependency requires Keras at least 2.13.1 and below 2.14. The initial replay kept Python 3.11.0, TensorFlow 2.13.0 and NumPy 1.23.5, with Keras 2.13.1, OpenCV 4.11 and a Tk-capable interpreter.
5. The local FER folder contains the Goodfellow reference. The saved training log has two rows, with validation accuracy about 38.74% and 39.18%. The nine later Keras checkpoints and filenames do not establish the origin or test accuracy of the 2019 HDF5. [Hash evidence](../engineering.md) links that file to Arriaga.

### Replay after the dependency upgrade

The maintained environment uses Python 3.11, TensorFlow 2.20.0, Keras 3.16.0 and NumPy 1.26.4. The period launcher reproduced [the saved reference](reference.json) exactly. For [the desktop run](desktop.json), only the three upgraded package version fields changed. Both programs and the HDF5 checkpoint remained unchanged. Follow the [current installation instructions](README.md#recreate-the-desktop-demonstrations) when reproducing this study.

## Submitted-code lineage

| File and lines | Review |
|---|---|
|real_time_emotion_recognition.py 1–24|Loads OpenCV and Keras resources from the current directory, configures seven labels and suppresses a warning.|
|25–53|Creates the camera, Tk container, image and probability canvases, stop button and immediate update.|
|54–66|Retries a failed read, resizes to width 640, converts to grayscale and calls Haar at scale 1.1 with five neighbors.|
|67–78|Selects the largest area, creates a 64-square crop, divides by 255, adds the batch axis and obtains softmax scores.|
|79–94|Clears score bars only during detection. A new image object is added to the canvas each frame. The three-frame replay observed both behaviors.|
|95–102|Window shutdown releases the capture. A Tk main loop starts when invoked directly.|
|load_and_process.py 1–9|The hard-coded CSV path and 48-pixel target require a separate training dataset.|
|10–21|Parses space-separated pixels and one-hot encodes labels without respecting the original Usage field.|
|22–29|The default training transformation maps to [−1,1]. The archived live program uses [0,1].|
|train_emotion_classifier.py 1–23|Imports the loader and mini-XCEPTION, selects batch 32, 10,000 maximum epochs, patience 50 and a 48-square input.|
|24–40|Configures geometric augmentation, Adam and categorical cross-entropy.|
|41–53|Defines CSV logging, early stopping, learning-rate adjustment and validation-loss checkpointing. Filenames include validation accuracy.|
|54–68|Splits randomly without a seed or participant grouping, then fits on batches. Do not interpret a random validation score as held-out PrivateTest performance.|
|cnn.py 1–12|Imports layer types and regularization.|
|13–54|The simple CNN uses paired convolutions, average pooling, dropout and global average pooling.|
|55–103|The simpler network downsamples through strides and flattens the final activations.|
|104–180|Tiny XCEPTION uses separable residual blocks at 8, 16, 32 and 64 channels.|
|181–257|Mini-XCEPTION uses an eight-channel stem, four residual stages through 128 channels, a seven-channel projection and spatial averaging. This is the selected training family.|
|258–304|The larger variant uses a 32/64 stem and wider residual blocks. Direct execution prints a simple CNN summary instead of training the selected model.|

## Cognitive attendance prototype

| File | Line-by-line trace grouped by operation |
|---|---|
|add_student.py|1–9 camera and dlib setup. 10–24 insert or update the SQLite record. 26–36 collect enrollment fields and derive a two-character ID. 37–51 save up to 20 crops. 53–54 close resources. A short suffix can conflate people.|
|global_variables.py|1 fixed person group shared by service calls.|
|create_person_group.py|1–7 initialize service configuration. 8–12 search for an existing group and exit. 13–15 create a group.|
|create_person.py|1–7 setup. 8–14 create a remote person and find the local row. 15–22 write the service ID into that row if present.|
|add_person_faces.py|1–10 setup. 11–21 retrieve the remote ID. 23–30 enumerate local JPEGs. 31–37 request detection, require one face and enroll, with a delay.|
|train.py|1–6 configure the service. 7–8 request person-group training, with no local expression training.|
|get_status.py|1–6 configure the service. 7–8 print group status.|
|demo.py|1–5 iterate pictures. 6–8 remove and recreate the crop directory. 9–11 call detection, spreadsheet setup and identification. This is a destructive batch driver.|
|detect.py|1–9 load dlib. 10–15 read a picture and create the crop directory. 16–17 save detected regions by index.|
|spreadsheet.py|1–14 initialize workbook dependencies, date and database. 15–30 extend an existing daily header. 31–53 create a roster from database rows and save the workbook.|
|identify.py|1–21 select workbook, sheet and date column. 22–31 configure service, database and a fixed 60-entry counter. 32–55 use a service candidate and local lookup for every crop. 57–65 mark presence and save. 66–77 commented demonstration. The supplied dated workbooks are historical outputs.|

Python 2 syntax, older workbook APIs and an external service separate this branch from the expression project. Preserve the distinction between counting detected regions and naming students.

## Desktop attendance prototype

The manual requests Python 3.6 and a Windows-oriented sequence of enrollment, training, recognition and viewing a dated sheet.

| File | Line-by-line trace grouped by operation |
|---|---|
|firstpage.py|1–12 create Tk. 13–25 dispatch capture, training and recognition through the Windows launcher, then call a sound function absent from the imports. 26–36 open developer information, exit or show a dated sheet. 37–59 build controls.|
|dataset_capture.py|1–20 prepare the directory, ID, camera and cascade. 22–46 detect and save grayscale images. 47–61 stop by key or sample count and release the device.|
|training_dataSet.py|1–7 create LBPH and a cascade. 8–29 parse IDs from names and redetect faces in the samples. 31–35 fit and save a trainer. Path capitalization differs from the capture routine.|
|recognizer.py|1–19 require a profile cascade, trained LBPH file and camera. 20–28 predict on grayscale profile regions. 29–56 map four IDs, suppress repeated rows and count unknowns. 58–72 overlay, sound, time limit and cleanup. An eight-second timer and a distance threshold do not evaluate facial expression.|
|xlwrite.py|1–22 imports and inert example. 23–36 reopen or initialize an XLS file. 37–58 update a fixed row, persist under the date and return the name.|
|firebase/firebase_ini.py|1–5 imports. 6–17 define a storage upload function. The recognizer imports the module but does not call this function in its active path.|
|reports.py|1–12 create Tk. 13–29 launch three local documents or return to the menu. 31–48 create controls. The referenced reports do not exist at those relative paths.|

The archived tree lacks the requested profile cascade and trained LBPH output. The optional developer site has 11 HTML files and one CSS file. diet1frame1first.html (1–74, 75–134) embeds two frames and a typewriter script. diet1.html (1–19, 20–50) selects content frames and rotates slides. dietslideshow.html (1–37, 38–82) combines automatic and manual controls. trial2.html (1–78, 79–112) combines styles with developer links and leftover unrelated paths. diet1frame1.html (1–33) points at Windows images. diet1frame2.html (1–35) uses a table. diet1frame3 through diet1frame7 (30, 37, 34, 35 and 37 lines) are preformatted content. slider.css (1–82, 83–143, 144–210) provides general components, layout, animations and colors. None implements an expression model.

## Activity prototype

| File | Line-by-line trace grouped by operation |
|---|---|
|human_activity_reco.py|1–20 parse model, labels and optional video. 21–35 load labels, OpenCV DNN and source. 38–57 read 16 disjoint frames and exit on an incomplete clip. 59–70 resize to 112-square, subtract channel means, reshape to NCTHW and obtain one action. 73–85 annotate and display the batch.|
|human_activity_reco_deque.py|1–26 parse inputs and set clip size. 27–40 initialize a 16-slot deque, network and source. 43–61 append each new frame until full. 64–74 run overlapping clips. 77–87 annotate the most recent frame and handle quit. The deque stores a reference to that frame, so drawn content can enter later inputs.|

The folder includes a roughly 60-second sample video and 400 Kinetics label lines. The required action network is missing. The second 18-second video elsewhere in the prototypes remains private. The useful design idea is bounded history. The new application retains only scores and timings, avoiding image feedback between clips.
