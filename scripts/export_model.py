import torch, torchvision, os
os.makedirs('models', exist_ok=True)
weights = torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
base = torchvision.models.segmentation.deeplabv3_resnet50(weights=weights).eval()

class ForegroundProxy(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m=m
    def forward(self, x):
        out = self.m(x)['out']
        prob = torch.softmax(out, dim=1)
        return 1.0 - prob[:,0:1,:,:]

dummy = torch.randn(1,3,512,512)
torch.onnx.export(ForegroundProxy(base), dummy, 'models/roof_seg.onnx',
                  input_names=['input'], output_names=['prob'], opset_version=17)
print('Exported models/roof_seg.onnx')
