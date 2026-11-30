# Pedestrian Detection and Tracking in Video with YOLOv8 and Optical Flow (MOT17)

A computer-vision system that detects pedestrians in video sequences and keeps each one's identity over time (*Multiple Object Tracking*). It combines a modern deep-learning detector with a classical optical-flow tracker.

---

## Research question

Can a lightweight detector (YOLOv8n), combined with a simple optical-flow + IoU tracker, keep pedestrian identities consistent in real urban scenes? Where are its limits?

## Methodology

1. **Data**: the **MOT17** benchmark in COCO format ([Kaggle: mot17-coco](https://www.kaggle.com/datasets/nhnhunhch/mot17-coco)), with real 1920×1080 sequences and per-frame bounding-box annotations.
2. **Exploratory analysis**: objects per frame, track durations and ground-truth visualization (`notebooks/exploratorio.ipynb`).
3. **Detection**: pretrained YOLOv8n (`yolov8n.pt`), filtered to the *person* class.
4. **Tracking**: each box is propagated with **Lucas–Kanade optical flow**, and detections are associated with tracks by **IoU**.
5. **Evaluation**: detection Precision, Recall and F1 against the ground truth, plus a video with the tracks overlaid.

## Results (300 validation frames)

| Metric | Value |
|---|---|
| Precision | **0.883** |
| Recall | 0.163 |
| F1 | 0.275 |

**Analysis:** the system is highly precise (almost no false alarms), but its recall is low. The cause is the YOLOv8n model, the smallest variant, which misses small, distant or occluded pedestrians; these are very common in MOT17. The clearest improvements are a larger detector, a lower confidence threshold, and full MOT metrics (MOTA, MOTP, IDF1).

Outputs are in `results/cis_val_run/`: figures, `detections.csv`, `tracks.csv`, JSON metrics and the video `tracking_result.mp4`. See the full web report (in Spanish) at [`index.html`](https://jogarzonpa-lang.github.io/pedestrian-detection-tracking-yolov8/) and a video walkthrough at `data/explicacion.mp4`.

## Project structure

```
├── src/
│   ├── data_loader.py     # COCO image and annotation loading
│   ├── detector.py        # YOLOv8 wrapper
│   ├── tracker.py         # optical flow + IoU tracking
│   ├── eval.py            # detection metrics
│   ├── convert_video.py
│   ├── utils.py
│   └── run_pipeline.py    # entry point
├── notebooks/exploratorio.ipynb
├── data/mot17/            # images and annotations
├── results/               # pipeline outputs
├── yolov8n.pt
├── run_pipeline.sh
└── requirements.txt
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/run_pipeline.py --images data/mot17/images \
    --annotations data/mot17/annotations/train.json \
    --out results/cis_val_run --detector yolov8n.pt --device cpu --n 300
```

```python
from src.detector import YOLODetector
from src.tracker import OpticalFlowTracker
from src.eval import detection_metrics
```

**Tech stack:** Python · Ultralytics YOLOv8 · OpenCV (Lucas–Kanade) · NumPy · Pandas · Matplotlib

---

### Authorship

Team project developed at Universidad Nacional de Colombia (Medellín) by **José Sebastián Garzón Parra**, Santiago Betancur Montoya, Reinaldo David López Narváez and Mónica Paola Vargas Tirado.
**My main contribution:** analysis and write-up of the results, conclusions and references.
