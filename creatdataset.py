import os
import cv2
import numpy as np
from utils import keep_image_size_open

# 设置文件夹路径


rgb_folder1 = "dataset3/train" 
rgb_folder2 = "dataset3/test"
v_channel_folder = "dataset3/hsv"  

edge_folder = "dataset3/label/mask"   # 要进行边缘检测的文件夹，使用label来进行边缘检测
edges_output_folder = "dataset3/label/edge"   # 保存边缘检测结果的文件夹

# 创建输出文件夹（若不存在）
os.makedirs(v_channel_folder, exist_ok=True)
os.makedirs(edges_output_folder, exist_ok=True)


# 处理 RGB 图片，转换为 HSV 并提取 V 通道
for image_folder in (rgb_folder1, rgb_folder2):
    for filename in os.listdir(image_folder):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            continue
        image_path = os.path.join(image_folder, filename)
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read {image_path}")
        value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
        output_path = os.path.join(v_channel_folder, filename.split('.')[0] + '.png')
        if not cv2.imwrite(output_path, value):
            raise OSError(f"Could not write {output_path}")

for filename in os.listdir(edge_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        # 读取图像
        img_path = os.path.join(edge_folder, filename)
        img = keep_image_size_open(img_path)
        img = np.array(img)

        # 使用 Canny 边缘检测
        edges = cv2.Canny(img, 100, 200)

        # 保存边缘检测结果
        edges_path = os.path.join(edges_output_folder, filename.split('.')[0]+'.png')
        cv2.imwrite(edges_path, edges)
        print(f"保存边缘检测图像: {edges_path}")