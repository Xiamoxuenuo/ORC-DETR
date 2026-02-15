# Model Configuration and File Call Instructions
The ORC-DETR folder contains the ultralytics folder, the dataset folder, and seven Python (.py) files.
- The **ultralytics** folder contains the code for various model architectures.
- The **dataset** folder contains a dataset and its corresponding configuration file (YAML).
- The **export.py** script is designed to export models in the ONNX format.
- The **get_FPS.py** script is designed to compute the FPS (Frames Per Second) value.This is a script designed specifically to test the inference performance of the model.Its core objectives are to measure the model’s inference latency, calculate the FPS (frames per second), compute the standard deviation of the latency, and report the size of the model weight file.The script supports CUDA/CPU devices, batch inference, half-precision (FP16) inference, and other related features.
- The **heatmap.py** script is used to generate heatmaps.This is a model interpretability visualization script based on the Grad-CAM (Class Activation Mapping) family of algorithms.Its core function is to generate heatmaps for pre-trained models used in tasks such as object detection, instance segmentation, pose estimation, rotated object detection (OBB), and image classification, visually showing the image regions the model “focuses on” during inference.The script supports multiple CAM visualization methods and allows customization of the confidence threshold, target layers, heatmap renormalization rules, and other settings.It finally outputs image files overlaid with heatmaps, which are used to analyze the model’s decision‑making logic and assist in model optimization.
- The **quantize.py** script is designed to perform quantization on machine learning models.This script is designed for precision optimization (including quantization and precision reduction) of models in ONNX format. The primary goal is to minimize the volume and enhance the inference speed of FP32 (32-bit floating point) precision ONNX models for rotated object detection (OBB) via dynamic Int8 quantization. Furthermore, the script reserves commented-out code for FP16 (half-precision) conversion, enabling support for two distinct precision optimization approaches that are suitable for diverse deployment scenarios such as edge devices and GPU-based inference.
- The **train.py** script is designed to initiate and execute model training by calling the relevant model architectures.
- The **val.py** script is designed to perform performance validation for pre-trained models
- The **detect.py** script is designed to call the model and perform direct detection operations.This is an object detection inference script for YOLO series models based on the Ultralytics library. Its core function is to load pre-trained models, perform object detection on test images in a specified directory, and customize the saving rules for detection results. The script retains multiple sets of test code for different models/datasets (in commented-out state), facilitating quick switching to test different models.

------------

## Main experiment
In the Comparison Experiment of Table 3 of the paper, the models of YOLOv8m-OBB, YOLOv11m-OBB, RT-DETR-OBB, and ORC-DETR are defined in:
- The configuration file of the **ORC-DETR** model proposed in the paper is `rtdetr-r18-ContextGuided-AADA-obb.yaml`
- The **YOLOv8m-OBB** model calls `ultralytics/cfg/models/v8/yolov8-obb.yaml` in **train.py**
- The **YOLOv10m-OBB** model calls `ultralytics/cfg/models/v10/yolov10-obb.yaml` in **train.py**
- The **RT-DETR-OBB** model calls `ultralytics/cfg/models/rt-detr/rtdetr-r18-obb.yaml` in **train.py**
- Other models need to be deployed independently.

| Model                     | Origin     | Params (Mb) | GFLOPs | P     | R     | F1    | mAP   | FPS (bs=1) |
|---------------------------|------------|-------------|--------|-------|-------|-------|-------|------------|
| R3Det[26]                 | AAAI'21    | 41.6        | 128.4  | 25.3  | 17.3  | 20.6  | 30.3  | 41.3       |
| Rotated Faster-RCNN-OBB[27] | ICRSA'20  | 41.1        | 211.3  | 15.4  | 26.4  | 19.5  | 34.4  | 38.1       |
| Oriented R-CNN[28]        | ICCV'21    | 41.1        | 211.4  | 16.9  | 28.0  | 21.1  | 42.0  | 41.6       |
| RoI Transformer[5]        | CVPR'19    | 55.0        | 104.9  | 22.5  | 27.7  | 24.8  | 40.2  | 26.6       |
| KLD[29]                   | NeurIPS'21 | 41.6        | 128.4  | 59.7  | 42.3  | 49.5  | 34.9  | 41.3       |
| Rotated ATSS-OBB[30]      | CVPR'20    | 41.5        | 127.5  | 54.6  | 47.4  | 50.7  | 40.2  | 41.3       |
| KFIoU[22]                 | ICLR'23    | 41.6        | 128.4  | 59.0  | 48.0  | 52.9  | 42.1  | 41.3       |
| CFA[31]                   | CVPR'21    | 36.6        | 75.9   | 51.2  | 59.1  | 54.9  | 49.3  | 29.5       |
| AO2-DETR[17]              | TCSVT'23   | 40.8        | 80.7   | 44.6  | 50.1  | 47.2  | 27.8  | 14.3       |
| ARS-DETR[32]              | TGRS'24    | 41.5        | 81.8   | 63.0  | 42.5  | 50.8  | 40.2  | 12.4       |
| YOLOv8m-OBB[33]           | -          | 25.2        | 80.8   | 70.8  | 74.5  | 72.6  | 74.3  | 104.2      |
| YOLOv11m-OBB[34]          | -          | **19.9**    | **71.3** | 69.1  | 75.3  | 72.1  | 72.6  | **115.5**  |
| RT-DETR-OBB               | CVPR'24    | 25.2        | 104.2  | 71.5  | 74.7  | 73.1  | 73.2  | 101.0      |
| ORC-DETR                  | -          | **19.7**    | 90.4   | **78.2** | **78.0** | **78.1** | **79.6** | **114.9**  |
Based on the ORC-dataset, the following code is used to invoke the model in **train.py**：
```python
model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-obb.yaml")  # build a new model from YAML
results = model.train(data="dataset/data-obb.yaml",
                      cache=False,
                      batch=8,
                      workers=8,
                      device='0',
                      project='runs/train',
                      name='rtdetr-obb',
                      epochs=400,
                      imgsz=640)
```

In the experiments of different angle modeling methods in Table 1 of the paper, the CSL, GMM and GWD methods are defined in the `ultralytics\utils\csl.py`, and it is necessary to modify the call in `ultralytics\models\utils\loss.py`:
```python
# CSL loss
angle_loss = csl_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask], target_scores_sum)

# GMM loss
angle_loss = gmm_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask], target_scores_sum)

# GWD loss
angle_loss = gwd_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
```
| Model               | P    | R    | F1   | mAP  | FPS  |
|---------------------|------|------|------|------|------|
| ORC-DETR with GWD   | 78.1 | 74.7 | 76.4 | 78.2 | 113.6|
| ORC-DETR with GMM   | 78.1 | 76.3 | 77.2 | 78.7 | 113.6|
| ORC-DETR with CSL   | 78.2 | 78.0 | 78.1 | 79.6 | 114.9|

Additional experiments were conducted on different datasets, including the simulation of diverse lighting conditions for the dataset and the expansion of the dataset scale. The approach for invoking the model remained consistent with the aforementioned method. For detailed information about the dataset, please refer to the GitHub repository: https://github.com/Xiamoxuenuo/ORC-dataset.

------------

## Ablation Study
Ablation experiments of Table 8 of the paper was conducted on the ORC-dataset, where the baseline model was set to RT-DETR, and the approach for invoking the model was consistent with the aforementioned method.

| SDLA | CSL | AADA | P    | R    | F1   | mAP  |
|------|-----|------|------|------|------|------|
|      |     |      | 71.5 | 74.7 | 73.1 | 73.2 |
| ✓    |     |      | 75.0 | **78.4** | 76.7 | 77.3 |
| ✓    | ✓   |      | 77.2 | 77.0 | 77.1 | 78.7 |
| ✓    | ✓   | ✓    | **78.2** | 78.0 | **78.1** | **79.6** |
1. The base model is:
```python
model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-obb.yaml")
```
2. For integrating the SDLA module into the model, please use the following code to invoke the model in **train.py**:
```python
model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-ContextGuideFPN-obb.yaml")
```
3. The CSL module is integrated into the file `ultralytics\utils\loss.py`. To exclude the CSL module, please replace it with the file `ultralytics\models\utils\loss.py`
4. To invoke the version containing all modules, please do so in **train.py**:
```python
model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-ContextGuided-AADA-obb.yaml")
```

The analysis experiment on feature alignment methods presented in Table 9 of the paper was also conducted on the ORC-dataset.

| Model              | Params(Mb) | GFLOPs | P    | R    | F1   | mAP  |
|--------------------|------------|--------|------|------|------|------|
| RT-DETR-MHSA       | 25.2       | 104.2  | 71.5 | 74.7 | 73.1 | 73.2 |
| RT-DETR-DA         | **25.1**   | 104.4  | 72.2 | 77.8 | 74.9 | 76.2 |
| RT-DETR-AADA       | **25.1**   | 104.4  | 74.5 | 79.8 | 77.1 | 78.2 |
| RT-DETR-AADA-Scale | **25.1**   | 104.4  | **75.8** | **80.9** | **78.3** | **79.1** |

The DA and AADA attention mechanism modules are defined in `ultralytics/nn/modules/attention.py`.The file `ultralytics/nn/modules/transformer.py` contains the classes TransformerEncoderLayer_DAttention (DA), TransformerEncoderLayer_AADAttention (AADA), and the classic TransformerEncoderLayer (MHSA).
1. To avoid introducing a learnable scaling factor, please set `self.direction_scale` to a fixed value (0.1) in the file `ultralytics/nn/modules/attention.py`.
2. For RT-DETR-MHSA, please use the following code to invoke the model in **train.py**:
```python
model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-obb.yaml")
```
3. For RT-DETR-DA, please use the following code to invoke the model in **train.py**:
```python
model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-Dattention-obb.yaml")
```
4. For RT-DETR-AADA, please use the following code to invoke the model in **train.py**:
```python
model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-AADA-obb.yaml")
```
