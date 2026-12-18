# SkateSense

Recognises figure-skating jumps from an ordinary video and tells the skater what to fix.

Upload a clip and SkateSense classifies the jump (**Axel, Flip, Lutz, Salchow or Toe Loop**), checks body
angles frame by frame, and returns an annotated video plus a downloadable report of the frames where
technique broke down. Capstone project, B.Tech CSE, PES University.

## How it works

```mermaid
flowchart LR
    V[Video upload] --> P["MediaPipe Pose<br/>33 landmarks × (x, y, z)"]
    P --> N["Normalise<br/>centre on hips, scale by shoulder width"]
    N --> S["30-frame sequence<br/>30 × 99 features"]
    S --> M["BiLSTM classifier<br/>128 → 64 units"]
    M --> J[Jump type + confidence]
    N --> A["Joint-angle checks<br/>knees · hips · elbows · shoulder tilt"]
    A --> F[Frame-level feedback]
    J --> O[Annotated video + report]
    F --> O
```

- **Pose, not pixels.** Every frame is reduced to 33 body landmarks with MediaPipe, so the model learns
  movement rather than rink, costume or camera.
- **Normalisation.** Landmarks are centred on the hip midpoint and scaled by shoulder width, so a skater
  near the camera and one far away produce the same sequence.
- **Model.** Two stacked bidirectional LSTMs (128 and 64 units) with dropout, over 30-frame windows, with
  masking for frames where no pose was detected. Early stopping on validation accuracy.
- **Feedback.** Knee, hip and elbow angles and shoulder tilt are checked against general ranges and
  jump-specific ones; failing joints are drawn in red on the output video and listed in the report.

## The web app

Flask app with accounts, a dashboard, upload with live progress, per-video results, history and a
report download. Analysis runs in a background thread so the page stays responsive.

## Results, honestly

The dataset is small: **50 clips, 10 per jump**, giving a **10-clip test set**. On that set the model
classifies **6 of 10** correctly. It gets every Axel and Salchow right, and never predicts Toe Loop,
confusing it with Salchow. Both take off travelling backwards, and what tells them apart (the edge,
and the toe pick on a Toe Loop) is a detail 33 body landmarks barely capture, so with this little data
the pose sequences alone are not enough to separate them.

| Training | Confusion matrix |
|---|---|
| ![Accuracy](docs/accuracy_graph.png) | ![Confusion matrix](docs/confusion_matrix.png) |

A 10-clip test set is too small for the accuracy figure to mean much in either direction. The clear next
step is more clips per jump, followed by cross-validation instead of a single split.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # set SECRET_KEY; ADMIN_PASSWORD is optional
python app.py               # http://127.0.0.1:5000
```

The trained model is included in `model_files/`, so the app runs without retraining.

### Retrain

`real_skating_dataset.csv` holds the extracted pose landmarks (no video). To rebuild from your own
clips, put them in `videos/<Jump name>/` and run:

```bash
python 01_extract_dataset.py    # videos → landmark CSV
python 02_train_bilstm.py       # CSV → model, scaler, label encoder, graphs
```

`03_predict_skating_video_visual.py` runs the full analysis on one video from the command line.

## Stack

Python · TensorFlow/Keras · MediaPipe · OpenCV · scikit-learn · pandas · Flask · Flask-Login ·
SQLAlchemy · SQLite

## Project layout

```
app.py                  Flask routes, upload handling, background analysis
utils.py                SkatingAnalyzer: pose extraction, classification, angle checks, video annotation
models.py               User, Video, Report tables
config.py               settings, read from the environment
01_extract_dataset.py   build the landmark dataset from videos
02_train_bilstm.py      train and evaluate the BiLSTM
model_files/            trained model, scaler and label encoder
templates/, static/     web UI
```
