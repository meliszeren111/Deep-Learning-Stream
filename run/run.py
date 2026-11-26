import torch

from process.model_selection.select_model import select_deep_learning_model

model, info = select_deep_learning_model("ResNet", in_channels=3, num_classes=2)
model.eval()

with torch.no_grad():
    out = model(torch.randn(4, 3, 32, 32))

print(info, "->", out.shape)