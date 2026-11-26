# Cricket Highlight Generator

A Python pipeline that finds exciting cricket deliveries and exports them as a stitched highlight video. It combines audio energy spikes, scoreboard OCR, and a CNN run-up detector.

## Pipeline

1. **Audio analysis** — extracts the video's audio and finds sudden RMS-energy increases with `librosa` and `scipy`. Spikes are used as an excitement signal.
2. **Scoreboard OCR** — uses EasyOCR to locate a scoreboard and samples it every three seconds. Increases in the displayed overs are treated as completed deliveries.
3. **Event filtering** — keeps deliveries with an audio spike from 30 seconds before through 10 seconds after the over update.
4. **Run-up detection** — loads the included Keras model and scans only the 25-second window before each filtered delivery to estimate the run-up start. If no run-up is found, the pipeline uses a time-based fallback.
5. **Clip generation** — adds a short lead-in and ending around each delivery, then concatenates the clips into `final_cricket_highlights.mp4`.

## Project files

```text
.
├── cricket_runup_final.h5     # CNN model used for run-up detection
├── orchestration.py           # End-to-end pipeline
└── modules/
    ├── audio_module.py        # Audio spike detection
    ├── ocr_module.py          # Scoreboard and overs OCR
    └── vision_module.py       # CNN run-up detection
```

## Requirements

- Python 3.10 or newer
- FFmpeg available on your system (MoviePy uses it to read and write video)
- The Python packages imported by the project:

```powershell
python -m pip install numpy scipy librosa "moviepy>=2,<3" opencv-python easyocr tensorflow
```

TensorFlow and EasyOCR may need additional platform-specific setup for GPU acceleration. The pipeline currently initializes EasyOCR with `gpu=True`; if you do not have a supported GPU setup, change that argument to `gpu=False` in `orchestration.py`.

## Run

1. Place the input match video in the project root and name it `Cricket_match.mp4`.
2. Ensure `cricket_runup_final.h5` is in the project root (the model is included in this repository).
3. From the project root, run:

   ```powershell
   python orchestration.py
   ```

4. When processing succeeds, find `final_cricket_highlights.mp4` in the project root.

The first EasyOCR run may download its language model. The match video and generated highlight video are local inputs/outputs and are not included in this repository.

## Push this project to GitHub

Create an empty repository on GitHub (do not initialize it with a README, license, or `.gitignore`), then run these commands from this project directory in PowerShell. Replace the URL with the HTTPS or SSH URL for your repository:

```powershell
git init
git add .
git status
git commit -m "Initial project upload"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Before committing, check `git status`: Python cache files and local `.mp4` video files are ignored. The model file is about 11 MB, below GitHub's 100 MB per-file limit. If a cache was already staged before adding the ignore rules, unstage it with `git rm -r --cached modules/__pycache__` before committing.
