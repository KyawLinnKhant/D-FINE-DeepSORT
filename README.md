# D-FINE + DeepSORT People Tracking

**Author:** Kyaw Linn Khant

![Python](https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-D--FINE-EE4C2C?style=flat-square&logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-Video-5C3EE8?style=flat-square&logo=opencv)
![DeepSORT](https://img.shields.io/badge/DeepSORT-Tracking-444444?style=flat-square)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Supervision-444444?style=flat-square)

A computer vision pipeline for camera footage, built as a data science technical test. The open-source D-FINE detector finds people in every frame, DeepSORT gives each person a persistent ID across frames, and the results are exported as annotated videos with movement trails, plus an alternative heatmap view built with YOLOv8 and Supervision.

Portfolio page: [kyawlinnkhant.github.io/KyawLinnKhant/project.html?id=dfine-deepsort](https://kyawlinnkhant.github.io/KyawLinnKhant/project.html?id=dfine-deepsort)

---

## Pipeline

```
20 camera frames (.jpg)
        │
        ▼
D-FINE (HGNetv2-S, Objects365 → COCO weights)
        │  person boxes + scores
        ▼
Custom box drawing ──► results/output.mp4          (detections on every frame)
        │
        ▼
DeepSORT (motion + appearance embeddings)
        │  persistent track IDs
        ▼
ID labels + trails ──► results/tracking_output.mp4 (tracks, 10 fps)

Alternative: YOLOv8n-seg + Supervision ──► occupancy heatmap
```

## What the notebook does

1. **Detection.** Runs D-FINE on every frame using the `dfine_hgnetv2_s_obj2coco` config and checkpoint. CrowdHuman weights were not available, so the Objects365-pretrained, COCO-finetuned model is used. Custom bounding boxes are drawn and the first and last frames are shown with `plt.imshow()`.
2. **Detection video.** The annotated frames are written out as `results/output.mp4`.
3. **Tracking.** DeepSORT (`deep_sort_realtime`) assigns each person a unique ID. Each ID gets its own colour, the ID is printed at the top right of its box, and a trail shows where that person has moved. Exported as `results/tracking_output.mp4`.
4. **Heatmap.** A second method with YOLOv8n segmentation and Roboflow Supervision builds a heatmap of where people spend time.
5. **Written answers.** The notebook ends with answers on why the method works, how it would handle large crowds, and how to rebuild timestamps when video metadata is corrupted.

## Tracker settings

ID switches appeared when two people overlapped or partly hid each other. They were reduced by tuning DeepSORT and keeping both motion and appearance cues in the association step:

```python
DeepSort(max_age=30, n_init=3, max_cosine_distance=0.3, nn_budget=100)
```

Detections below a 0.5 confidence score are dropped before tracking.

## Run it

The notebook is written for Google Colab with a GPU runtime.

1. Open `KyawLinnKhant_Data_Science_Technical_Test.ipynb` in Colab.
2. Upload the frames as `/content/data.zip`; the notebook unzips them to `/content/data/data`.
3. Download the D-FINE checkpoint `dfine_s_obj2coco.pth` to `/content/` (see the D-FINE repo releases).
4. Run all cells. The installation cell clones D-FINE and installs the other dependencies.
5. The last cell zips `/content/results` for download.

## Open-source projects used

- [D-FINE](https://github.com/Peterande/D-FINE)
- [deep_sort_realtime](https://github.com/levan92/deep_sort_realtime)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Roboflow Supervision](https://github.com/roboflow/supervision)

The camera frames were provided for the test and are not included in this repo.
