import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

# --- H1: Simple U-Net (Custom) ---
class SimpleUNet(nn.Module):
    def __init__(self):
        super(SimpleUNet, self).__init__()
        def double_conv(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
        self.d1 = double_conv(1, 64)
        self.pool = nn.MaxPool2d(2)
        self.d2 = double_conv(64, 128)
        self.d3 = double_conv(128, 256)
        self.d4 = double_conv(256, 512)
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.u1 = double_conv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.u2 = double_conv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.u3 = double_conv(128, 64)
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        c1 = self.d1(x); p1 = self.pool(c1)
        c2 = self.d2(p1); p2 = self.pool(c2)
        c3 = self.d3(p2); p3 = self.pool(c3)
        c4 = self.d4(p3)
        x = self.up1(c4); x = torch.cat([x, c3], dim=1); x = self.u1(x)
        x = self.up2(x); x = torch.cat([x, c2], dim=1); x = self.u2(x)
        x = self.up3(x); x = torch.cat([x, c1], dim=1); x = self.u3(x)
        return self.out(x)

# --- H2: Attention U-Net (Custom) ---
class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, kernel_size=1, padding=0), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, kernel_size=1, padding=0), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, kernel_size=1, padding=0), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        g1 = self.W_g(g); x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        return x * self.psi(psi)

class AttentionUNet(nn.Module):
    def __init__(self):
        super(AttentionUNet, self).__init__()
        def double_conv(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)
            )
        self.d1 = double_conv(1, 64); self.pool = nn.MaxPool2d(2)
        self.d2 = double_conv(64, 128)
        self.d3 = double_conv(128, 256)
        self.d4 = double_conv(256, 512)
        self.d5 = double_conv(512, 1024)
        self.up1 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.att1 = AttentionBlock(F_g=512, F_l=512, F_int=256)
        self.u1 = double_conv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.att2 = AttentionBlock(F_g=256, F_l=256, F_int=128)
        self.u2 = double_conv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att3 = AttentionBlock(F_g=128, F_l=128, F_int=64)
        self.u3 = double_conv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att4 = AttentionBlock(F_g=64, F_l=64, F_int=32)
        self.u4 = double_conv(128, 64)
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        c1 = self.d1(x); p1 = self.pool(c1)
        c2 = self.d2(p1); p2 = self.pool(c2)
        c3 = self.d3(p2); p3 = self.pool(c3)
        c4 = self.d4(p3); p4 = self.pool(c4)
        c5 = self.d5(p4)
        x = self.up1(c5); x = self.att1(g=x, x=c4); x = torch.cat([x, c4], dim=1); x = self.u1(x)
        x = self.up2(x); x = self.att2(g=x, x=c3); x = torch.cat([x, c3], dim=1); x = self.u2(x)
        x = self.up3(x); x = self.att3(g=x, x=c2); x = torch.cat([x, c2], dim=1); x = self.u3(x)
        x = self.up4(x); x = self.att4(g=x, x=c1); x = torch.cat([x, c1], dim=1); x = self.u4(x)
        return self.out(x)

# --- H3/H4: ResNet34 Wrapper ---
def get_resnet_model():
    """Returns the ResNet34-UNet architecture used for H3, H4, and H5"""
    return smp.Unet(encoder_name="resnet34", in_channels=1, classes=1)