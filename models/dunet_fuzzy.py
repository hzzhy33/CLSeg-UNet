from torch import nn
import torch
from torch.nn import functional as F
from models.fuzzy import *

class Conv_Block(nn.Module):   #卷积
    def __init__(self, in_channel, out_channel):
        super(Conv_Block, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 3, 1, 1, padding_mode='reflect', 
                      bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(0.3),
            nn.LeakyReLU(),
            nn.Conv2d(out_channel, out_channel, 3, 1, 1, padding_mode='reflect', 
                      bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(0.3),
            nn.LeakyReLU()
            )
        
    def forward(self, x):
        return self.layer(x)
    
    
class DownSample(nn.Module):    #下采样
    def __init__(self, channel):
        super(DownSample, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(channel, channel,3,2,1,padding_mode='reflect',
                      bias=False),
            nn.BatchNorm2d(channel),
            nn.LeakyReLU()
            
            )
        
    def forward(self,x):
        return self.layer(x)
    
    
class UpSample(nn.Module):   #上采样（最邻近插值法）
    def __init__(self, channel):
        super(UpSample, self).__init__()
        self.layer = nn.Conv2d(channel, channel//2,1,1)
        
    def forward(self,x, feature_map):
        up = F.interpolate(x, scale_factor=2, mode='nearest')
        out = self.layer(up)
        return torch.cat((out,feature_map),dim=1)
    
    
class DUNet(nn.Module):
    def __init__(self):
        super(DUNet, self).__init__()
        self.Segc1=Conv_Block(3,64)
        self.Segd1=DownSample(64)
        self.Segc2=Conv_Block(64, 128)
        self.Segd2=DownSample(128)
        self.Segc3=Conv_Block(128,256)
        self.Segd3=DownSample(256)
        self.Segc4=Conv_Block(256,512)
        self.Segd4=DownSample(512)
        self.Segc5=Conv_Block(512,1024)
        self.Segu1=UpSample(1024)
        self.Segc6=Conv_Block(1024,512)
        self.Segu2=UpSample(512)
        self.Segc7=Conv_Block(512,256)
        self.Segu3=UpSample(256)
        self.Segc8=Conv_Block(256,128)
        self.Segu4=UpSample(128)
        self.Segc9=Conv_Block(128,64)

        self.Edgec1=Conv_Block(1,64)
        self.Edged1=DownSample(64)
        self.Edgec2=Conv_Block(64, 128)
        self.Edged2=DownSample(128)
        self.Edgec3=Conv_Block(128,256)
        self.Edged3=DownSample(256)
        self.Edgec4=Conv_Block(256,512)
        self.Edged4=DownSample(512)
        self.Edgec5=Conv_Block(512,1024)
        self.Edgeu1=UpSample(1024)
        self.Edgec6=Conv_Block(1024,512)
        self.Edgeu2=UpSample(512)
        self.Edgec7=Conv_Block(512,256)
        self.Edgeu3=UpSample(256)
        self.Edgec8=Conv_Block(256,128)
        self.Edgeu4=UpSample(128)
        self.Edgec9=Conv_Block(128,64)
        
        self.fuzzy1=FuzzyLearning(512,2,3)
        self.fuzzy2=FuzzyLearning(256,2,3)
        self.fuzzy3=FuzzyLearning(128,2,3)
        self.fuzzy4=FuzzyLearning(64,2,3)

        self.Segout = nn.Conv2d(64,1,3,1,1)
        self.SegTh = nn.Sigmoid()
        self.Edgeout = nn.Conv2d(64,1,3,1,1)
        self.EdgeTh = nn.Sigmoid()

       
        
    def forward(self,x,y):
        EdgeR1 = self.Edgec1(y)
        SegR1 = (self.Segc1(x) )
        EdgeR2 = self.Edgec2(self.Edged1(EdgeR1))
        SegR2 = (self.Segc2(self.Segd1(SegR1)) )
        EdgeR3 = self.Edgec3(self.Edged2(EdgeR2))
        SegR3 = (self.Segc3(self.Segd2(SegR2)) )
        EdgeR4 = self.Edgec4(self.Edged3(EdgeR3))
        SegR4 = (self.Segc4(self.Segd3(SegR3)) )
        EdgeR5 = self.Edgec5(self.Edged4(EdgeR4))
        SegR5 = (self.Segc5(self.Segd4(SegR4)) )
        EdgeO1 = self.Edgec6(self.Edgeu1(EdgeR5,EdgeR4))
        SegO1 = (self.Segc6(self.Segu1(SegR5,self.fuzzy1(EdgeR4, SegR4))) )
        EdgeO2 = self.Edgec7(self.Edgeu2(EdgeO1,EdgeR3))
        SegO2 = (self.Segc7(self.Segu2(SegO1,self.fuzzy2(EdgeR3, SegR3))) )
        EdgeO3 = self.Edgec8(self.Edgeu3(EdgeO2,EdgeR2))
        SegO3 = (self.Segc8(self.Segu3(SegO2,self.fuzzy3(EdgeR2, SegR2))) )
        EdgeO4 = self.Edgec9(self.Edgeu4(EdgeO3,EdgeR1))
        SegO4 = (self.Segc9(self.Segu4(SegO3,self.fuzzy4(EdgeR1, SegR1))) )
        Edge = self.Edgeout(EdgeO4)
        Seg = self.Segout(SegO4)
        Seg = self.SegTh(Seg)
        Edge = self.EdgeTh(Edge)
        return Seg, Edge