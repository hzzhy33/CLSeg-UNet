# Lip-Segment-U-Net-Fuzzy-Fusion

## Ⅰ. Introduction
This repository implements a dual-path U-Net framework called CLSeg-UNet that integrates edge detection and fuzzy logic reasoning for robust lip segmentation, including data preparation, training, inference and evaluation utilities. An additional U-Net path is designed to fully exploit the edge information as an auxiliary to facilitate regional feature learning. A Gaussian convolution module is introduced to the fuzzy fusion module to transform the sharp edges in edge feature maps into more diffuse, fuzzy edges to better compensate for the deviation from ground-truth lip edges. A progressive training strategy is proposed to fully consider the difference of convergence rate of two U-Net paths.

## Ⅱ. Data Preparation
- Place the images into [dataset1/](dataset1/) or [dataset2/](dataset2/). Each directory should contain subfolders such as `train/`, `test/`, `label/`, etc.
- Process the RGB images, convert them to HSV, and extract the V channel by running: 
```sh
python creatdataset.py
```
- Export the image filenames from dataset into text lists saved in [test.txt](test.txt) and [train.txt](train.txt), for convenient batch processing, evaluation, or use as custom dataset index files by running: 
```sh
python getname.py
```

## Ⅲ. Train
- Select model (eg. `net = DUNet()`)
- Dataset path: [dataset1/](dataset1/) or [dataset2/](dataset2/)
- Set parameters (`lr`, `batch_size`, `max_epoch`, etc)
- Model and pretrained weight saving path: [pretrained_model/](pretrained_model/)
- Output visualization saving path: [log/output/](log/output/), the image content is a stacked tensor [ground-truth mask, predicted mask, predicted edge]
- Run:
```sh
python train.py
```

## Ⅳ. Test (Segmentation)
- Select model
- Set trained model path, test dataset path, hsv image path (if using DUnet), segmentation result path [segresult/](segresult/)
- Run:
```sh
python seg.py
```

## Ⅴ. Evaluation
- Set prediction directory path(segmentation result of running `seg.py`)
- Set ground-truth label directory path
- Evaluate model performance based on the mask images, calculating metrics such as IoU, Dice, Accuracy, and Hausdorff distance by running:
```sh
python eval.py
```

## Ⅵ. More Info
- Models are defined in [models/](models/)

## Ⅶ. References
