import numpy as np
import random

import torch
from torchvision import transforms as T
from torchvision.transforms import functional as F


def pad_if_smaller(img, size, fill=0):
    # 如果图像最小边长小于给定size，则用数值fill进行padding
    min_size = min(img.size)
    if min_size < size:
        ow, oh = img.size
        padh = size - oh if oh < size else 0
        padw = size - ow if ow < size else 0
        img = F.pad(img, (0, 0, padw, padh), fill=fill)
    return img


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, hsv, target, edge):
        for t in self.transforms:
            img, hsv, target, edge = t(img, hsv, target, edge)
        return img, hsv, target, edge


class RandomResize(object):
    def __init__(self, min_size, max_size=None):
        self.min_size = min_size
        if max_size is None:
            max_size = min_size
        self.max_size = max_size

    def __call__(self, image, hsv, target, edge):
        size = random.randint(self.min_size, self.max_size)
        # 这里size传入的是int类型，所以是将图像的最小边长缩放到size大小
        image = F.resize(image, size)
        hsv = F.resize(hsv,size)
        # 这里的interpolation注意下，在torchvision(0.9.0)以后才有InterpolationMode.NEAREST
        # 如果是之前的版本需要使用PIL.Image.NEAREST
        target = F.resize(target, size, interpolation=T.InterpolationMode.NEAREST)
        edge = F.resize(edge, size, interpolation=T.InterpolationMode.NEAREST)
        return image, hsv, target, edge


class RandomHorizontalFlip(object):
    def __init__(self, flip_prob):
        self.flip_prob = flip_prob

    def __call__(self, img, hsv, target, edge):
        if random.random() < self.flip_prob:
            img = F.hflip(img)
            hsv = F.hflip(hsv)
            target = F.hflip(target)
            edge = F.hflip(edge)
        return img, hsv, target, edge


class RandomCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, img, hsv, target, edge):
        img = pad_if_smaller(img, self.size)
        hsv = pad_if_smaller(hsv, self.size)
        target = pad_if_smaller(target, self.size, fill=255)
        edge = pad_if_smaller(edge, self.size)
        crop_params = T.RandomCrop.get_params(img, (self.size, self.size))
        img = F.crop(img, *crop_params)
        hsv = F.crop(hsv, *crop_params)
        target = F.crop(target, *crop_params)
        edge = F.crop(edge, *crop_params)
        return img, hsv, target, edge


class CenterCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, image, target):
        image = F.center_crop(image, self.size)
        target = F.center_crop(target, self.size)
        return image, target


class ToTensor(object):
    def __call__(self, img, hsv, target, edge):
        img = F.to_tensor(img)
        hsv = F.to_tensor(hsv)
        edge = F.to_tensor(edge)
        target = F.to_tensor(target)
        return img, hsv, target, edge


class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, img, hsv, target, edge):
        img = F.normalize(img, mean=self.mean, std=self.std)
        #hsv = F.normalize(hsv, mean=self.mean, std=self.std)
        return img, hsv, target, edge
