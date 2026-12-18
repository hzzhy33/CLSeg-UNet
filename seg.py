
import torch
import os
from utils import *
from torchvision.utils import save_image
from torchvision import transforms
import time

#==================================
# 使用其他模型时，在此处导入相关的py文件
from models.dunet_fuzzy import *

#==================================
# 设置使用模型,同时修改模型名字便于保存
net = DUNet()
model_name = 'DUNet'
#==================================
# 训练好后模型的保存路径
pth_savepath = 'pretrained_model'

#==================================
# 数据集路径
dataset_path = 'dataset3'


#==================================
# 测试集、欲分割的图片路径
data_path = os.path.join(dataset_path,'test')

#==================================
# 使用DUnet时所需的hsv图像路径
hsv_path = os.path.join(dataset_path,'hsv')

#==================================
# 分割后的掩码保存路径
save_path = 'segresult'

#dataset2:normMean = [0.593, 0.410, 0.349],normStd = [0.177, 0.168, 0.154]
#dataset1:normMean = [0.572, 0.515, 0.487],normStd = [0.202, 0.203, 0.202]

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

def main():
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    global net
    net = net.to(device)

    # weight_path_best = os.path.join(pth_savepath,model_name+ '-best' +'.pth')
    # weight_path_new = os.path.join(pth_savepath,model_name+ '-new' +'.pth')
    weight_path = os.path.join(pth_savepath,model_name +'_dataset3_5.pth')

    if os.path.exists(weight_path):
        net.load_state_dict(torch.load(weight_path, map_location=device))
        print('success load weight from {}'.format(weight_path))
    else:
        raise FileNotFoundError(weight_path)
    net.eval()
    start_time = time.time()

    # Use a fresh output directory so previous masks cannot affect evaluation.
    os.makedirs(save_path, exist_ok=False)
    os.makedirs(os.path.join(save_path, 'edge'))

    for f in os.listdir(data_path):
        with torch.no_grad():
            
            image_data,origin_size = keep_image_size_open(os.path.join(data_path, f),get_size=1)
            image_data_tensor = transform(image_data).to(device)
            if model_name == 'DUNet':
                hsv_img = keep_image_size_open(os.path.join(hsv_path,f.split('.')[0]+'.png'),mode=1)
                hsv_img_tensor = transforms.Compose([transforms.ToTensor()])(hsv_img).to(device)
                mask,edge = net(image_data_tensor.unsqueeze(0),hsv_img_tensor.unsqueeze(0))
                save_image(edge,f'{save_path}/edge/{os.path.splitext(f)[0]}_edge.jpg')
            else:
                mask = net(image_data_tensor.unsqueeze(0))
            
            save_image(mask,f'{save_path}/{os.path.splitext(f)[0]}.jpg')
    
    end_time = time.time()
    print(f"运行时间：{end_time - start_time:.4f} 秒")
            


if __name__ == '__main__':
    main()