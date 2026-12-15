# Emotion AI: Real-Time Face Emotion Recognition

<div align="center">

![React](https://img.shields.io/badge/React-18.2-61dafb?style=flat&logo=react&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-6.4-646cff?style=flat&logo=vite&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5.0-3178c6?style=flat&logo=typescript&logoColor=white)
![Zustand](https://img.shields.io/badge/Zustand-State-black?style=flat&logo=react&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11+-3776ab?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-ff6f00?style=flat&logo=tensorflow&logoColor=white)

Detects faces in a local webcam feed and classifies seven facial expressions with a Keras mini-XCEPTION model, streamed to a React dashboard. Runs locally; there is no hosted demo because it needs your camera and a Python backend.

</div>

---

## Overview

**Emotion AI** (2026) is a real-time emotion recognition system that uses **Computer Vision** and **Deep Learning** on a local camera feed. A **Flask** backend runs face + emotion inference on-device; a **React** dashboard streams the overlay and charts the seven-class probabilities.

The system uses **MediaPipe** for face detection (falling back to Haar cascades if MediaPipe is not installed) and a **TensorFlow/Keras** mini-XCEPTION model (`models/_mini_XCEPTION.102-0.66.hdf5`) for emotion classification across 7 states: *Angry, Disgust, Scared, Happy, Sad, Surprised, and Neutral*.

## Screenshots

Framed captures of the live app (current UI). Idle dashboard only — no camera feed or faces.

<div align="center">

<img src="docs/screenshots/01-home.webp" alt="Emotion AI idle dashboard: Start Analysis, empty charts, and timeline" width="720" />

<img src="docs/screenshots/02-theme.webp" alt="Emotion AI dashboard in light theme with the same idle layout" width="720" />

<img src="docs/screenshots/03-shortcuts.webp" alt="An earlier version of the dashboard keyboard shortcuts help" width="720" />

<img src="docs/screenshots/04-recording.webp" alt="Session recording armed from the header before camera start" width="720" />

</div>

## Key Features

### Modern Frontend Experience
- **UI**: Built with **Shadcn/UI**, **Radix Primitives**, and **Glassmorphism** aesthetics.
- **State Management**: Powered by **Zustand** for seamless global state sharing across components.
- **Data Visualization**: Real-time emotion probability charts using **Recharts**.
- **Smooth Animations**: Powered by **Framer Motion** for fluid transitions and layout shifts.
- **Responsive Layout**: Optimized single-page dashboard that adapts to all screen sizes.

### Advanced AI Backend
- **Multi-Stage Pipeline**: 
  1. Face detection (MediaPipe Face Mesh)
  2. Region of Interest (ROI) extraction
  3. Emotion Classification (CNN Model)
- **Streaming Architecture**: Low-latency MJPEG video streaming via Flask.

### Utilities
- **Session Recording**: Capture emotion data sessions for analysis.
- **Export Data**: Download session history as **JSON** or **CSV** for external processing.
- **Keyboard Shortcuts**: Controls for camera, sound, fullscreen, and clearing history.
- **Audio Feedback**: Context-aware sound effects for interactions.

---

## Technology Stack

| Domain | Technology | Usage |
|:---:|:---|:---|
| **Frontend** | **React 18** + **Vite** | Core UI Framework |
| | **TypeScript** | Type Safety |
| | **Tailwind CSS** | Styling engine |
| | **Zustand** | Global State Management |
| | **TanStack Query** | Server State / API Caching |
| | **Framer Motion** | Animations |
| | **Recharts** | Data Visualization |
| **Backend** | **Python 3.11+** | Core Logic |
| | **Flask** | Web Server / API |
| | **TensorFlow** | Emotion Classification Model |
| | **OpenCV** | Image Processing |
| | **MediaPipe** | Face Detection |

---

## Quick Start

### Prerequisites
- **Node.js** v18+ 
- **Python** 3.11+
- **pip** & **npm**

### Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/mangeshraut712/Real-Time-Face-Emotion-Recognition-System.git
   cd Real-Time-Face-Emotion-Recognition-System
   ```

2. **Setup Backend**
   ```bash
   # Create virtual environment (recommended)
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate

   # Install Python dependencies
   pip install -r requirements.txt
   ```

3. **Setup Frontend**
   ```bash
   cd src/web/frontend
   npm install
   npm run build
   cd ../../..
   ```

4. **Run the Application**
   ```bash
   # Run via script (handles both backend and frontend serving)
   python run_web.py
   # OR
   ./scripts/start.sh
   ```

   Open your browser at `http://localhost:5000`.

---

## Keyboard Shortcuts

| Shortcut | Description |
|:---:|:---|
| `Ctrl + C` | Toggle Camera On/Off |
| `Ctrl + S` | Toggle Sound Feedback |
| `Ctrl + F` | Toggle Fullscreen |
| `Ctrl + X` | Clear Session History |

Use **Export Session** in the dashboard header to download JSON.

---

## Project Structure

```
├── src/
│   ├── core/               # Machine Learning Logic
│   │   ├── face_detector.py     # Face Detection (MediaPipe)
│   │   └── emotion_detector.py  # Emotion Prediction (TF)
│   ├── gui/                # Desktop Application (PyQt/Tkinter)
│   ├── web/
│   │   ├── app.py          # Flask Application Entry
│   │   └── frontend/       # React Application
│   │       ├── src/
│   │       │   ├── components/  # Dashboard, Header, Charts
│   │       │   ├── store.ts     # Zustand Store
│   │       │   └── lib/         # Utilities (API, Utils)
│   │       └── dist/            # Built Frontend Assets
├── models/                 # Pre-trained .h5 Models
├── scripts/                # Launch & Test Scripts
├── docs/                   # Screenshots & docs
│   └── screenshots/        # Product UI captures
└── tests/                  # Unit & Integration Tests
```

---

## Contributing

Contributions are welcome! Please feel free to submit pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <b>Elevating Human-Computer Interaction through Emotion AI</b>
</div>

---

<!-- codex:project-diagram:start -->

## Project Diagram

```mermaid
flowchart LR
    A["User"] --> B["Web UI"]
    B --> C["Inference / API"]
    C --> D["Models / Data"]
    B -. feedback .-> A
```

_How the web layer connects to model or document processing logic._

<!-- codex:project-diagram:end -->
