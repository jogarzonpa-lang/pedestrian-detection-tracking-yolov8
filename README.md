# Detección y seguimiento de peatones en video con YOLOv8 y flujo óptico (MOT17)

Sistema de visión por computador que detecta peatones en secuencias de video y les asigna una identidad a lo largo del tiempo (*Multiple Object Tracking*). Combina un detector moderno basado en deep learning con un rastreador clásico de flujo óptico.

---

## Pregunta de investigación

¿Puede un detector ligero (YOLOv8n) combinado con un rastreador sencillo de flujo óptico e IoU mantener identidades consistentes de peatones en escenas urbanas reales? ¿Dónde están sus límites?

## Metodología

1. **Datos**: benchmark **MOT17** en formato COCO ([Kaggle: mot17-coco](https://www.kaggle.com/datasets/nhnhunhch/mot17-coco)), con secuencias reales de 1920×1080 y anotaciones de *bounding boxes* por frame.
2. **Análisis exploratorio**: objetos por frame, duración de las trayectorias y visualización del *ground truth* (`notebooks/exploratorio.ipynb`).
3. **Detección**: YOLOv8n preentrenado (`yolov8n.pt`), filtrado para la clase *persona*.
4. **Seguimiento**: propagación de cada caja con **flujo óptico Lucas–Kanade** y asociación de detecciones a trayectorias mediante **IoU**.
5. **Evaluación**: Precision, Recall y F1 de la detección frente al *ground truth*, más un video con las trayectorias superpuestas.

## Resultados (300 frames de validación)

| Métrica | Valor |
|---|---|
| Precision | **0.883** |
| Recall | 0.163 |
| F1 | 0.275 |

**Análisis:** el sistema es muy preciso (casi no da falsas alarmas), pero su *recall* es bajo. La causa es el modelo YOLOv8n, el más pequeño, que no detecta peatones pequeños, lejanos o tapados por otros, algo muy común en MOT17. Las líneas de mejora más claras son usar un detector más grande, bajar el umbral de confianza y añadir métricas MOT completas (MOTA, MOTP e IDF1).

Los resultados se encuentran en `results/cis_val_run/`: figuras, `detections.csv`, `tracks.csv`, métricas en JSON y el video `tracking_result.mp4`. El reporte web completo está en [`index.html`](index.html) y una explicación en video en `data/explicacion.mp4`.

## Estructura

```
├── src/
│   ├── data_loader.py     # lectura de imágenes y anotaciones COCO
│   ├── detector.py        # wrapper de YOLOv8
│   ├── tracker.py         # tracking con flujo óptico + IoU
│   ├── eval.py            # métricas de detección
│   ├── convert_video.py
│   ├── utils.py
│   └── run_pipeline.py    # punto de entrada
├── notebooks/exploratorio.ipynb
├── data/mot17/            # imágenes y anotaciones
├── results/               # salidas del pipeline
├── yolov8n.pt
├── run_pipeline.sh
└── requirements.txt
```

## Cómo ejecutarlo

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

**Tecnologías:** Python · Ultralytics YOLOv8 · OpenCV (Lucas–Kanade) · NumPy · Pandas · Matplotlib

---

### Autoría

Proyecto desarrollado en equipo en la Universidad Nacional de Colombia, Sede Medellín, por **Jose Sebastián Garzón Parra**, Santiago Betancur Montoya, Reinaldo David López Narváez y Mónica Paola Vargas Tirado.
**Mi aporte principal:** el análisis y la redacción de los resultados, las conclusiones y las referencias.
