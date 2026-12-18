from PIL import Image
import torch
import numpy as np
import cv2
import itertools
import os
import glob
from torch import nn

def keep_image_size_open(path, size=(256, 256),mode = 0,get_size = 0):
    img = Image.open(path)
    origin_size = img.size
    temp = max(img.size)
    if mode == 1:
        img.convert('L')
        mask = Image.new('L', (temp, temp), color=0)
    else:
        mask = Image.new('RGB', (temp, temp), (0,0,0))
    mask.paste(img, (0,0))
    mask = mask.resize(size)
    if get_size == 1:
        return mask,origin_size
    else:
        return mask
    
def keep_image_size_mid(path, size=(256, 256),mode = 0,get_size = 0):
    img = Image.open(path)
    origin_size = img.size
    temp = max(img.size)
    if mode == 1:
        img.convert('L')
        mask = Image.new('L', (temp, temp), color=0)
    else:
        mask = Image.new('RGB', (temp, temp), (0,0,0))
    start_x = int((temp - origin_size[0]) / 2)
    start_y = int((temp - origin_size[1]) / 2)
    mask.paste(img, (start_x,start_y))
    mask = mask.resize(size)
    if get_size == 1:
        return mask,origin_size
    else:
        return mask
    
def init_weights(m):
    if isinstance(m, nn.Conv2d):
        # 对卷积层使用 He 初始化（适合 ReLU 激活函数）
        torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)  # 偏置初始化为0
    elif isinstance(m, nn.Linear):
        # 对全连接层使用 Xavier 初始化（适合 Sigmoid 或 Tanh 激活函数）
        torch.nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)  # 偏置初始化为0
    elif isinstance(m, nn.BatchNorm2d):
        # 对批量归一化层初始化权重为1，偏置为0
        torch.nn.init.constant_(m.weight, 1)
        torch.nn.init.constant_(m.bias, 0)

def mask_to_image_color(mask):
    mask = mask.transpose((1, 2, 0))
    image_color = np.zeros_like(mask, np.uint8)
    # image_color = np.stack([image_color]*3).transpose((1,2,0))
    for h, w in itertools.product(range(image_color.shape[0]), range(image_color.shape[1])):
        if mask[h, w].all() == 1:
            image_color[h, w] = [255, 255, 255]
        else:
            image_color[h, w] = [0, 0, 0]
    return Image.fromarray(image_color)

def changelabel(path):
    for item in glob.glob(path):
        img = cv2.imread(item, 0)
        #img[img != 255] = 0
        # img[img == 1] = 255
        img[img == 255] = 1
 
        os.remove(item)
        cv2.imwrite(item, img)

def get_mean_std(imgs_path):
 
    # img_h, img_w = 32, 32
    img_h, img_w = 256, 256   #根据自己数据集适当调整，影响不大
    means, stdevs = [], []
    img_list = []

    imgs_path_list = os.listdir(imgs_path)
    
    len_ = len(imgs_path_list)
    i = 0
    for item in imgs_path_list:
        img = cv2.imread(os.path.join(imgs_path,item))
        img = cv2.resize(img,(img_w,img_h))
        img = img[:, :, :, np.newaxis]
        img_list.append(img)
        i += 1
        print(i,'/',len_)    
    
    imgs = np.concatenate(img_list, axis=3)
    imgs = imgs.astype(np.float32) / 255.
    
    for i in range(3):
        pixels = imgs[:, :, i, :].ravel()  # 拉成一行
        means.append(np.mean(pixels))
        stdevs.append(np.std(pixels))
    
    # BGR --> RGB ， CV读取的需要转换，PIL读取的不用转换
    means.reverse()
    stdevs.reverse()

    print("normMean = {}".format(means))
    print("normStd = {}".format(stdevs))