import torch
import torch.nn.functional as F

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        :param alpha: 类别权重系数（正类的权重，控制类不平衡）
        :param gamma: Focal Loss 的 gamma 因子，控制对难分类样本的关注程度
        :param reduction: 损失的返回方式：'none' | 'mean' | 'sum'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs 为网络的输出（logits），需要先通过 sigmoid 转换为概率值
        # DUNet输出时已激活，无需再用sigmoid
        # inputs = torch.sigmoid(inputs) 

        # 正类（目标为 1）和负类（目标为 0）对应的概率
        p_t = inputs * targets + (1 - inputs) * (1 - targets)

        # Focal Loss 核心公式
        loss = -self.alpha * (1 - p_t) ** self.gamma * torch.log(p_t + 1e-6)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class DiceLoss(torch.nn.Module):
    def __init__(self, smooth=1):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, probs, true):
        probs = probs.view(-1)
        true = true.view(-1)
        intersection = (probs * true).sum()
        dice_score = (2. * intersection + self.smooth) / (probs.sum() + true.sum() + self.smooth)
        return 1 - dice_score


class MultiTaskLoss(torch.nn.Module):
    def __init__(self, edge_weight=1, seg_weight=1,smooth=1):
        super(MultiTaskLoss, self).__init__()
        self.edge_weight = edge_weight  # 边缘检测损失的权重
        self.seg_weight = seg_weight    # 分割损失的权重
        self.dice = DiceLoss(smooth)
        self.edge_lossfun = FocalLoss(alpha=0.25, gamma=2.0)
        self.seg_lossfun = FocalLoss(alpha=0.25, gamma=2.0)

    def forward(self, edge_pred, edge_target, seg_pred, seg_target):
        # 边缘检测
        # edge_loss = F.binary_cross_entropy(edge_pred, edge_target) 
        edge_loss = self.edge_lossfun(edge_pred, edge_target)

        # 图像分割：二元交叉熵损失
        seg_loss = F.binary_cross_entropy(seg_pred, seg_target) + self.dice(seg_pred, seg_target)
        # seg_loss = self.seg_lossfun(seg_pred, seg_target)

        # 总损失：根据权重组合
        total_loss = self.edge_weight * edge_loss + self.seg_weight * seg_loss

        return total_loss, edge_loss, seg_loss