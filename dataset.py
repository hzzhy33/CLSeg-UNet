import os
from torch.utils.data import Dataset
from utils import *
from torchvision import transforms
import transforms as T

#dataset2:normMean = [0.593, 0.410, 0.349],normStd = [0.177, 0.168, 0.154]
#dataset1:normMean = [0.572, 0.515, 0.487],normStd = [0.202, 0.203, 0.202]

class SegmentationPresetTrain:
    def __init__(self, base_size, crop_size, hflip_prob=0.5, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        min_size = int(0.5 * base_size)
        max_size = int(2.0 * base_size)

        trans = [T.RandomResize(min_size, max_size)]
        trans = []
        if hflip_prob > 0:
            trans.append(T.RandomHorizontalFlip(hflip_prob))
        trans.extend([
            T.RandomCrop(crop_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        self.transforms = T.Compose(trans)

    def __call__(self, img, hsv, target, edge):
        return self.transforms(img, hsv, target, edge)

def get_transform(train):
    # base_size = 520
    # crop_size = 480
    base_size = 256
    crop_size = 256

    return SegmentationPresetTrain(base_size, crop_size)

transform = get_transform(True)
# transform = transforms.Compose([
#     transforms.ToTensor()
#     ])

class MyDataset(Dataset):
    def __init__(self, path):   #拿到标签文件夹中图片的名字
        self.path = path
        self.name = os.listdir(os.path.join(path,'train'))
        
    def __len__(self):          #计算标签文件中文件名的数量
        return len(self.name)
    
    def __getitem__(self, index):   #将标签文件夹中的文件名在原图文件夹中进行匹配（由于标签是png的格式而原图是jpg所以需要进行一个转化）
        segment_name = self.name[index] #XX.png
        segment_path = os.path.join(self.path, 'label/mask', segment_name.split('.')[0]+'.png')
        image_path = os.path.join(self.path, 'train', segment_name) 
        edge_path = os.path.join(self.path,'label/edge', segment_name.split('.')[0]+'.png')
        hsv_path = os.path.join(self.path,'hsv', segment_name.split('.')[0]+'.png')
        
        segment_image = keep_image_size_open(segment_path,mode=1)  #等比例缩放
        image = keep_image_size_open(image_path)            #等比例缩放
        edge_image = keep_image_size_open(edge_path, mode=1)
        hsv_image = keep_image_size_open(hsv_path,mode=1)

        #return transform(image),transform(hsv_image),transform(segment_image),transform(edge_image)
        return transform(image,hsv_image,segment_image,edge_image)

if __name__ == "__main__":
    data = MyDataset("dataset")
    print(data[0][0].shape)
    print(data[0][1].shape)
    print(data[0][2].shape)
    print(data[0][3].shape)
