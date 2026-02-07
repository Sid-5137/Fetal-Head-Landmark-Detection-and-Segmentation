import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# --- Hypothesis 1 Helper ---
def get_h1_model():
    """Returns the ResNet18 modified for coordinate regression"""
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(512, 8)
    return model

# --- Hypothesis 2: U-Net ---
class SimpleUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=4):
        super().__init__()
        def double_conv(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
        self.conv1 = double_conv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = double_conv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = double_conv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.conv4 = double_conv(256, 512)
        
        self.up5 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv5 = double_conv(512, 256) 
        self.up6 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv6 = double_conv(256, 128)
        self.up7 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv7 = double_conv(128, 64)
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        c1 = self.conv1(x)
        p1 = self.pool1(c1)
        c2 = self.conv2(p1)
        p2 = self.pool2(c2)
        c3 = self.conv3(p2)
        p3 = self.pool3(c3)
        c4 = self.conv4(p3)
        u5 = self.up5(c4)
        u5 = torch.cat([u5, c3], dim=1) 
        c5 = self.conv5(u5)
        u6 = self.up6(c5)
        u6 = torch.cat([u6, c2], dim=1)
        c6 = self.conv6(u6)
        u7 = self.up7(c6)
        u7 = torch.cat([u7, c1], dim=1)
        c7 = self.conv7(u7)
        return self.final(c7)
    
class AttentiveFPNet(nn.Module):
    def __init__(self, out_channels=4):
        super().__init__()
        base_model = models.resnet18(pretrained=True)    
        self.layer0 = nn.Sequential(base_model.conv1, base_model.bn1, base_model.relu, base_model.maxpool)
        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4
        self.lat2 = nn.Conv2d(128, 64, kernel_size=1)
        self.lat3 = nn.Conv2d(256, 64, kernel_size=1)
        self.lat4 = nn.Conv2d(512, 64, kernel_size=1)
        self.attention_conv = nn.Sequential(
            nn.Conv2d(192, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.Sigmoid() 
        )
        self.final_conv = nn.Conv2d(192, out_channels, kernel_size=1)
        
    def forward(self, x):
        x0 = self.layer0(x)
        x1 = self.layer1(x0) 
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        p2 = self.lat2(x2)
        p3 = self.lat3(x3)
        p3 = F.interpolate(p3, size=p2.shape[2:], mode='bilinear', align_corners=False)
        p4 = self.lat4(x4)
        p4 = F.interpolate(p4, size=p2.shape[2:], mode='bilinear', align_corners=False)
        fused = torch.cat([p2, p3, p4], dim=1) 
        att_mask = self.attention_conv(fused)
        weighted_features = fused * att_mask 
        out = self.final_conv(weighted_features)
        out = F.interpolate(out, scale_factor=8, mode='bilinear', align_corners=False)
        
        return out