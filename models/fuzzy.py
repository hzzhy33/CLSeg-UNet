import torch
import torch.nn as nn
import torch.nn.functional as F

class FuzzyLearning(nn.Module):
    def __init__(self, in_channel, fuzzynum, fuzzychannel, kernel_size = 3):
        super(FuzzyLearning, self).__init__()
        
        self.kernel_size = kernel_size
        self.n = fuzzynum
        self.fuzzychannel = fuzzychannel
        self.T = 20
        self.mu = nn.Parameter(torch.randn((fuzzychannel, self.n)))
        self.sigma = nn.Parameter(torch.randn((fuzzychannel, self.n)))
        self.rules = nn.Parameter(torch.rand(fuzzychannel, self.n))

        self.conv1 = nn.Conv2d(in_channel, self.fuzzychannel, kernel_size=1)  
        self.conv2 = nn.Conv2d(self.fuzzychannel, in_channel//2, kernel_size=1) 
        self.conv3 = nn.Conv2d(in_channel, in_channel//2, kernel_size=1)
        self.leaky_relu = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm2d(self.fuzzychannel)
        self.bn2 = nn.BatchNorm2d(in_channel)

    def forward(self, x, seg):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.leaky_relu(x)
        feat = x.permute((0, 2, 3, 1))
        batchsize, h, w, fuzzychannel = feat.size()

        # 高斯核
        coords = torch.linspace(-(self.kernel_size // 2), self.kernel_size // 2, self.kernel_size)
        x, y = torch.meshgrid(coords, coords, indexing='ij')
        distance_squared = x**2 + y**2
        distance_squared = distance_squared.to(feat.device)
        weight_matrix = torch.zeros(batchsize, h, w, fuzzychannel, device=feat.device)

        # 遍历每个 fuzzychannel
        for c in range(self.fuzzychannel):
            # 针对当前通道的 n 个 sigma，生成 n 个高斯核
            channel_weights = []
            for sigma in self.sigma[c]:
                kernel = torch.exp(-distance_squared / (2 * sigma**2))
                kernel = kernel / kernel.sum()  # 归一化
                channel_weights.append(kernel)
            channel_weights = torch.stack(channel_weights, dim=0)  # [n, 3, 3]

            # 将 n 个高斯核融合成最终权重
            fused_kernel = channel_weights.mean(dim=0)  

            # 应用卷积，生成高斯权重矩阵
            feature_channel = feat[..., c].unsqueeze(1)  # 提取当前通道 [batchsize, 1, h, w]
            weight_channel = F.conv2d(
                feature_channel, 
                fused_kernel.unsqueeze(0).unsqueeze(0),  # [1, 1, 3, 3]
                padding=self.kernel_size // 2
            )
            weight_matrix[..., c] = weight_channel.squeeze(1)


        member = feat.unsqueeze(-1).expand(-1, -1, -1, -1, self.n) 
        member = torch.exp(-((member - self.mu)/self.sigma) ** 2) # fuzzy
        feat = torch.einsum("bhwcr,cr->bhwc", member, self.rules) # rule

        feat = feat * weight_matrix
        feat = feat.permute((0, 3, 1, 2))
        feat = self.conv2(feat)
        seg = self.conv3(seg)
        feat = torch.cat((seg,feat),dim=1)
        feat = self.bn2(feat)
        feat = self.leaky_relu(feat)
        return feat