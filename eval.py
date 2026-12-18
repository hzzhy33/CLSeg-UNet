import math
import os
from PIL import Image
import numpy as np
from scipy.spatial.distance import directed_hausdorff

#============================
# 设置模型生成的掩码位置
pred_dir = "segresult"

#============================
# 设置标签位置
true_dir = "dataset3/label/mask"


def read_mask_image(path,size=(256, 256),mode = 0):
    """
    读取掩码图像并将其转换为二值化的 NumPy 数组
    :param path: 掩码图像的路径
    :return: 二值化的 NumPy 数组
    """
    img = Image.open(path).convert('L')  # 转换为灰度图像
    
    if mode ==1:
        tmp = max(size)
        img = img.resize((tmp,tmp))
        # start_x = int((tmp - size[0]) / 2)
        # start_y = int((tmp - size[1]) / 2)
        img = img.crop((0, 0,size[0],size[1]))
    else:
        size = img.size
    mask = np.array(img)
    mask = (mask > 128).astype(np.uint8)  # 将像素值 > 128 的点视为目标区域（1），其余视为背景（0）
    return mask,size

def calculate_iou(pred, true):
    intersection = np.logical_and(pred, true)
    union = np.logical_or(pred, true)
    union = np.sum(union)
    if union == 0:
        iou = 1.0
    else:
        iou = np.sum(intersection) / union
    return iou

def calculate_dice(pred, true):
    intersection = np.sum(np.logical_and(pred, true))
    if (np.sum(pred) + np.sum(true)) == 0:
        dice = 1.0
    else:
        dice = (2. * intersection) / (np.sum(pred) + np.sum(true))

    return dice

def calculate_accuracy(pred, true):
    correct = np.sum(pred == true)
    total = pred.size
    accuracy = correct / total
    return accuracy

def calculate_hausdorff(pred, true):
    """
    计算 Hausdorff 距离
    :param pred: 预测的二值分割结果
    :param true: 真实的二值标注
    :return: Hausdorff 距离
    """
    pred_points = np.argwhere(pred)  # 获取预测掩码中所有为 1 的点坐标
    true_points = np.argwhere(true)  # 获取真实掩码中所有为 1 的点坐标
    
    # 计算 directed Hausdorff 距离，双向计算并取最大值作为最终的 Hausdorff 距离
    forward_hausdorff = directed_hausdorff(pred_points, true_points)[0]
    backward_hausdorff = directed_hausdorff(true_points, pred_points)[0]
    hausdorff_distance = max(forward_hausdorff, backward_hausdorff)
    
    return hausdorff_distance


def evaluate_masks(pred_dir, true_dir):
    """
    遍历文件夹中的所有掩码图像，计算每对掩码的评价指标
    :param pred_dir: 模型输出掩码图像的文件夹路径
    :param true_dir: 真实掩码图像的文件夹路径
    :return: 所有掩码图像对的 IoU、Dice 和准确率的平均值
    """
    iou_scores = []
    dice_scores = []
    accuracy_scores = []
    hd_scores = []
    
    # 获取文件夹中所有图像文件名
    pred_files = sorted(os.listdir(pred_dir))
    true_files = sorted(os.listdir(true_dir))
    maxhd = 0
    
    for pred_file in pred_files:
        if pred_file == 'edge':
            continue
        pred_path = os.path.join(pred_dir, pred_file)
        true_path = os.path.join(true_dir, pred_file.split('.')[0]+'.png')
        
        # 读取掩码图像
        true_mask,origin_size = read_mask_image(true_path)
        pred_mask,_ = read_mask_image(pred_path,origin_size,mode=1)
        

        # target_height, target_width = true_mask.shape[:2]

        # #width, height = pred_mask.size
        # pred_mask = pred_mask[:target_height, :target_width]
        
        # 计算评价指标
        iou = calculate_iou(pred_mask, true_mask)
        dice = calculate_dice(pred_mask, true_mask)
        accuracy = calculate_accuracy(pred_mask, true_mask)
        hd = calculate_hausdorff(pred_mask, true_mask)
        if iou == 1.0:
            continue
        if math.isinf(hd):
            hd = maxhd
            continue
        else:
            if hd > maxhd:
                maxhd = hd
        
        iou_scores.append(iou)
        dice_scores.append(dice)
        accuracy_scores.append(accuracy)
        hd_scores.append(hd)
        
        #print(f"{pred_file} - IoU: {iou:.4f}, Dice: {dice:.4f}, Accuracy: {accuracy:.4f}")
    
    # 计算所有图像对的平均值
    mean_iou = np.mean(iou_scores)
    mean_dice = np.mean(dice_scores)
    mean_accuracy = np.mean(accuracy_scores)
    mean_hd = np.mean(hd_scores)
    
    return mean_iou, mean_dice, mean_accuracy, mean_hd




if __name__ == "__main__":
    mean_iou, mean_dice, mean_accuracy, mean_hd = evaluate_masks(pred_dir, true_dir)

    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean Dice: {mean_dice:.4f}")
    print(f"Mean Accuracy: {mean_accuracy:.4f}")
    print(f"Mean Hausdorff Distance: {mean_hd:.4f}")
