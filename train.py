from torch import nn
from torch import optim
from tqdm import tqdm
import time
from utils import *
import torch
from dataset import *
from models.lossfun import *
from torchvision.utils import save_image
from torch.utils.data import DataLoader
import csv

#==================================
# 使用其他模型时，在此处导入相关的py文件
from models.dunet_fuzzy import *

#==================================
# 设置使用模型,同时修改模型名字便于保存
net = DUNet()
model_name = "DUNet"

#==================================
# 设置数据集路径
dataset_path = 'dataset3'


#==================================
# 设置训练轮数
max_epoch = 100

#==================================
# 设置损失函数
# 使用DUnet进行训练时，使用MultiTaskLoss()，其他模型可选nn.BCELoss()或根据原论文选择
loss_fun = MultiTaskLoss()

#==================================
# 设置学习率
lr = 0.0001

#==================================
# 设置batch_size,根据电脑性能设置
batch_size = 4

#==================================
# 设置模型保存路径
pth_savepath = 'pretrained_model'

#==================================
# 设置过程图保存路径
save_path = 'log/output'

#==================================
# 设置测试集保存路径
test_path = os.path.join(dataset_path,'test')

#==================================
# 使用DUnet时所需的测试集hsv图像路径
hsv_path = os.path.join(dataset_path,'hsv')

#==================================
# 冻结训练轮数
freeze_epoch = 50

#dataset2:normMean = [0.593, 0.410, 0.349],normStd = [0.177, 0.168, 0.154]
#dataset1:normMean = [0.572, 0.515, 0.487],normStd = [0.202, 0.203, 0.202]

def eval():
    net.eval()
    avg_test = []
    avg_seg = []
    avg_edge = []
    transform = transforms.Compose([
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
                                    ])
    for f in tqdm(os.listdir(test_path),desc='test batches'):
        with torch.no_grad():
            
            image_data,origin_size = keep_image_size_open(os.path.join(test_path, f),get_size=1)
            image_data_tensor = transform(image_data).to(device)
            segment_image = keep_image_size_open(os.path.join(dataset_path,'label/mask',f.split('.')[0]+'.png'),mode=1)
            segment_image = transforms.Compose([transforms.ToTensor()])(segment_image).to(device)
            if model_name == 'DUNet':
                hsv_img = keep_image_size_open(os.path.join(hsv_path,f.split('.')[0]+'.png'),mode=1)
                edge_image = keep_image_size_open(os.path.join(dataset_path,'label/edge',f.split('.')[0]+'.png'))
                edge_image = transforms.Compose([transforms.ToTensor()])(edge_image).to(device)
                hsv_img_tensor = transforms.Compose([transforms.ToTensor()])(hsv_img).to(device)
                out_image,out_edge = net(image_data_tensor.unsqueeze(0),hsv_img_tensor.unsqueeze(0))
                train_loss,edge_loss, seg_loss = loss_fun(out_edge,edge_image.unsqueeze(0),out_image, segment_image.unsqueeze(0))
                avg_seg.append(float(seg_loss.item()))
                avg_edge.append(float(edge_loss.item()))
            else:
                out_image = net(image_data_tensor.unsqueeze(0))
                train_loss = loss_fun(out_image,segment_image.unsqueeze(0))

            avg_test.append(float(train_loss.item()))
    loss_avg = sum(avg_test)/len(avg_test)
    
    if model_name == 'DUNet':
        seg__avg = sum(avg_seg)/len(avg_seg)
        edge_avg = sum(avg_edge)/len(avg_edge)
        print('{}-test_loss===>>{},edge_loss===>>{},seg_loss===>>{}'.format(epoch,loss_avg,edge_avg,seg__avg))
    else:
        print('{}-test_loss===>>{}'.format(epoch,loss_avg))

    return loss_avg
            

def load_pretrain_edge_weight(net):
    # 加载预训练的权重
    # pretrained_path = os.path.join(pth_savepath,dataset_path + '_unet-edge.pth')
    pretrained_path = os.path.join(pth_savepath, 'dataset3_unet-edge_100epoch.pth')
    if os.path.exists(pretrained_path):
        pretrained_weights = torch.load(pretrained_path, map_location='cpu')
        # 过滤仅与边缘检测相关的权重
        edge_weights = {k: v for k, v in pretrained_weights.items() if k.startswith("Edge")}
        # 加载到当前模型
        net.load_state_dict(edge_weights, strict=False) 
        print('success load edge weight')
    else:
        print('no pretrained edge weight')


def freeze(net,str = None):
    for param in net.parameters():
        param.requires_grad = True
    if str:
        for name, param in net.named_parameters():
            if name.startswith(str):
                param.requires_grad = False

if __name__ == "__main__":
    os.makedirs(pth_savepath, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)
    dic = []
    
    weight_path = os.path.join(pth_savepath, model_name + '_dataset3_5.pth')

    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    net = net.to(device)

    data_loader = DataLoader(MyDataset(dataset_path),batch_size=batch_size,shuffle=True) 
    # if os.path.exists(weight_path):
    #     net.load_state_dict(torch.load(weight_path))
    #     print('success load weight')
    # else:
    #     print('net init')
    #     net.apply(init_weights)
    #     if model_name == 'DUNet':
    #         load_pretrain_edge_weight(net)
    #         _ = 0

    print('net init')
    net.apply(init_weights)
    if model_name == 'DUNet':
        load_pretrain_edge_weight(net)
        _ = 0
        
    # opt = optim.Adam(net.parameters(),lr=lr)
    
    epoch = 0
    # opt = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=1e-4)
    train_losses = []
    edge_losses = []
    seg_losses = []
    while epoch < max_epoch:
        epoch_train_loss = 0.0
        epoch_edge_loss = 0.0
        epoch_seg_loss = 0.0
        
        net.train()
        if model_name == 'DUNet':
            if epoch < freeze_epoch:
                freeze(net,'Edge')
                opt = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=lr)
            else:
                freeze(net)
                opt = optim.Adam(net.parameters(),lr=lr)
        else:
            opt = optim.Adam(net.parameters(),lr=lr)
        start_time = time.time()
        for i, (image,hsv_image,segment_image,edge_image) in enumerate(tqdm(data_loader, desc="train batches")):
            image,hsv_image,segment_image,edge_image = image.to(device),hsv_image.to(device),segment_image.to(device),edge_image.to(device)
            
            if model_name == 'DUNet':
                out_image,out_edge = net(image,hsv_image)
                train_loss,edge_loss, seg_loss = loss_fun(out_edge,edge_image,out_image, segment_image)
                epoch_seg_loss += seg_loss.item()
                epoch_edge_loss += edge_loss.item()
                epoch_train_loss += train_loss.item()
            else:
                out_image = net(image)
                train_loss = loss_fun(out_image,segment_image)
            
            
            opt.zero_grad()
            if model_name == 'DUNet':
                if epoch < freeze_epoch:
                    seg_loss.backward()
                else:
                    train_loss.backward()
            else:
                train_loss.backward()
            opt.step()
            
            _image = image[0]
            _segment_image = segment_image[0]
            _out_image = out_image[0]
            
            if model_name == 'DUNet':
                _out_edge = out_edge[0] 
                img = torch.stack([_segment_image,_out_image, _out_edge],dim=0)
            else:
                img = torch.stack([_segment_image,_out_image],dim=0)
            save_image(img, f'{save_path}/{i}.jpg')
            
            
            
        
        
        train_losses.append(epoch_train_loss / len(data_loader))

        if model_name == 'DUNet':
            edge_losses.append(epoch_edge_loss / len(data_loader))
            seg_losses.append(epoch_seg_loss / len(data_loader))
            print('{}-train_loss===>>{},edge_loss===>>{},seg_loss===>>{}'.format(epoch,epoch_train_loss / len(data_loader),epoch_edge_loss / len(data_loader),epoch_seg_loss / len(data_loader)))
        else:
            print('{}-train_loss===>>{}'.format(epoch,epoch_train_loss / len(data_loader)))
        
        dic.append(epoch_train_loss / len(data_loader))
        end_time = time.time()
        print(f"运行时间：{end_time - start_time:.4f} 秒")
        #test_loss = eval()
        torch.save(net.state_dict(), weight_path)
        epoch += 1

    with open("loss-open_100epoch.csv", mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "TrainLoss", "EdgeLoss", "SegLoss"])
        for i in range(max_epoch):
            writer.writerow([
                i + 1,
                train_losses[i],
                edge_losses[i],
                seg_losses[i]
        ])
    print(dic)