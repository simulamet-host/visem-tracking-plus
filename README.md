# VISEM-Tracking-Plus

[**Paper · CBMI 2024**](https://doi.org/10.1109/CBMI62980.2024.10859223) · [**Dataset · Hugging Face**](https://huggingface.co/datasets/sperm-net/VISEM-Tracking-Plus) · [**YOLOv8S-OBB weights**](./bestYolov8S-obb.pt) · [**Citation**](#citation)

VISEM-Tracking-Plus provides two sets of bounding boxes for sperm detection on the same microscopy frames. We used the original [VISEM-Tracking](https://huggingface.co/datasets/sperm-net/VISEM-Tracking) boxes to prompt the Segment Anything Model (SAM), then fitted axis-aligned and oriented rectangles to the resulting masks. SAM runs during annotation. The trained detector can run on its own.

| Original boxes | SAM masks | Refined oriented boxes |
| :---: | :---: | :---: |
| ![Green axis-aligned boxes around sperm heads](p54/p54-f500-GT.jpg) | ![Colored masks generated from the original boxes](p54/p54-MASK.jpg) | ![Red boxes rotated to fit the masks](p54/p54-f500-OBB.jpg) |

*Sequence 54, frame 500. These images show the annotation process. Run the example below to see the detector’s predictions on this frame.*

## Choose your annotations

| Goal | Download | Label format |
| --- | --- | --- |
| Train a conventional detector | [Refined AABB](https://huggingface.co/datasets/sperm-net/VISEM-Tracking-Plus/resolve/main/VISEM-Tracking-Plus.zip) | Class, center x and y, width, height |
| Train a rotated detector or try the example | [Refined OBB](https://huggingface.co/datasets/sperm-net/VISEM-Tracking-Plus/resolve/main/VISEM-Tracking-Plus-OBB.zip) | Class, four (x, y) corner pairs |
| Work with tracking IDs or all three classes | [Original VISEM-Tracking](https://huggingface.co/datasets/sperm-net/VISEM-Tracking) | Original annotations with track IDs |

Both Plus archives contain the same 29,370 frames and 28,974 label files. Coordinates are normalized by image width and height. Plus focuses on class `0` (normal sperm). Keep the participant split and check the [dataset card](https://huggingface.co/datasets/sperm-net/VISEM-Tracking-Plus) for the 396 training frames without label files.

## Run the detector on one frame

In a fresh Python 3.12 environment, clone the repository and install Ultralytics.

```bash
git clone https://github.com/simulamet-host/visem-tracking-plus.git
cd visem-tracking-plus
python -m pip install ultralytics==8.4.237
```

Download the [OBB archive](https://huggingface.co/datasets/sperm-net/VISEM-Tracking-Plus/resolve/main/VISEM-Tracking-Plus-OBB.zip) into the repository root next to `bestYolov8S-obb.pt`. Leave the ZIP compressed. Run this Python example from that directory to draw the predicted boxes on a single validation image and save it as `prediction.jpg`.

```python
from zipfile import ZipFile
from io import BytesIO
from PIL import Image
from ultralytics import YOLO

with ZipFile("VISEM-Tracking-Plus-OBB.zip") as data:
    name = next(n for n in data.namelist() if n.endswith("/54_frame_500.jpg"))
    frame = Image.open(BytesIO(data.read(name))).convert("RGB")

model = YOLO("bestYolov8S-obb.pt", task="obb")
result = model.predict(frame, imgsz=640, conf=0.30, device="cpu")[0]
print(len(result.obb), "oriented detections")
result.save(filename="prediction.jpg", labels=False, conf=False, line_width=1)
```

The corresponding label file contains 26 boxes. The number of predictions can differ because the confidence threshold controls which detections the model returns.

## Results from the paper

Table II reports the following detection scores for the normal sperm class on held-out participants.

| Detector | Annotation set | mAP50 | mAP50–95 |
| --- | --- | ---: | ---: |
| YOLOv8S | Original AABB | 0.413 | 0.124 |
| YOLOv8S | Refined AABB | 0.696 | 0.307 |
| YOLOv8S-OBB | Refined OBB | 0.860 | 0.506 |

Each row uses the corresponding validation annotations. SAM also refined the validation labels, and the oriented detector used different pretraining. These scores show how well each model matches its own reference labels. Measuring the effect of annotation quality alone requires a common, independently labeled test set.

## Research scripts

The conversion scripts use NumPy and OpenCV. The scripts retain paths and settings from the experiments. Update the input, output and checkpoint paths before running them. The example above works independently of these scripts.

| Step | Files and settings |
| --- | --- |
| Generate masks from box prompts | [SAM example](testBBOX-SAM-segLabels.py) uses SAM-H. The paper used SAM-L. Obtain the appropriate checkpoint for your experiment. |
| Fit rectangles to masks | [Axis-aligned converter](converter-seg-to-aabb-bbox.py) and [oriented converter](converter-seg-to-obb.py) write single-class YOLO labels. |
| Train a detector | [Training script](train_yolo.py) defaults to YOLOv8n and the legacy dataset. For OBB training, select an OBB checkpoint and point the [OBB configuration](datasetYAML-for-OBBstyle.yaml) to the extracted OBB dataset root. |
| Inspect annotations | [AABB visualization](testSingleFrameAndSingleLabelVisualizeAABB.py) and [OBB visualization](testSingleFrameAndSingleLabelVisualizeOBB.py) draw labels on individual frames. |

## Citation

If you use the refined annotations, pipeline or trained detector, please cite [SAM in the Pipeline: Transforming Axis-Aligned to Oriented Bounding Boxes for Superior Sperm Detection](https://doi.org/10.1109/CBMI62980.2024.10859223). For the source videos and original annotations, credit [Thambawita et al., Scientific Data (2023)](https://doi.org/10.1038/s41597-023-02173-4).

```bibtex
@inproceedings{bentsen2024sam,
  title     = {{SAM} in the Pipeline: Transforming Axis-Aligned to Oriented Bounding Boxes for Superior Sperm Detection},
  author    = {Bentsen, Pål Andreas Hoven and Hicks, Steven and Jul, Eric and Halvorsen, Pål and Thambawita, Vajira},
  booktitle = {2024 International Conference on Content-Based Multimedia Indexing (CBMI)},
  pages     = {1--7},
  year      = {2024},
  doi       = {10.1109/CBMI62980.2024.10859223}
}
```
