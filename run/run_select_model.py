import torch

from process.model_selection.select_model import get_deep_learning_category, select_deep_learning_model

category = get_deep_learning_category("ResNet")
print("Kategori:", category)

model, info = select_deep_learning_model(
    model_name="ResNet",
    task="classification",
    hidden_layer_sizes=(128, 64),
    dropout=0.2,
    num_classes=3,
    input_dim=64,
    in_channels=3,
    random_state=42,
)

print(info)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



