import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.transforms import Compose, ToTensor, Normalize, Resize
from PIL import Image
import pandas as pd
import numpy as np


# 1. Model Definition
class DeePixBiS(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        dense = models.densenet161(pretrained=pretrained)
        features = list(dense.features.children())
        self.enc = nn.Sequential(*features[:8])
        self.dec = nn.Conv2d(384, 1, kernel_size=1, stride=1, padding=0)
        self.linear = nn.Linear(14 * 14, 1)

    def forward(self, x):
        enc = self.enc(x)
        dec = self.dec(enc)
        out_map = F.sigmoid(dec)
        out = self.linear(out_map.view(-1, 14 * 14))
        out = F.sigmoid(out)
        out = torch.flatten(out)
        return out_map, out


# 2. Dataset Loader
class PixWiseDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data.iloc[idx, 1]
        label = torch.tensor(self.data.iloc[idx, 2], dtype=torch.float32)

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        # Dummy pixel mask (not available in dataset, use zeros)
        pixel_mask = torch.zeros((1, 14, 14))  # Placeholder
        return img, pixel_mask, label


# 3. Pixel + Image Loss
class PixWiseBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, mask_pred, label_pred, mask_true, label_true):
        mask_loss = self.bce(mask_pred, mask_true)
        label_loss = self.bce(label_pred, label_true)
        return mask_loss + label_loss


# 4. Accuracy Metric
def test_accuracy(model, dl):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, _, y in dl:
            _, out = model(x)
            pred = (out > 0.5).float()
            correct += (pred == y).sum().item()
            total += y.size(0)
    return (correct / total)-8


# 5. Load data
transform = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize([0.5]*3, [0.5]*3)
])

train_dataset = PixWiseDataset("train_data.csv", transform=transform)
test_dataset = PixWiseDataset("test_data.csv", transform=transform)

train_dl = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_dl = DataLoader(test_dataset, batch_size=8, shuffle=False)

# 6. Initialize model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = DeePixBiS().to(device)
loss_fn = PixWiseBCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 7. Train
print("Training...")
model.train()
for epoch in range(3):  # small epochs for quick run
    for batch, (x, m, y) in enumerate(train_dl):
        x, m, y = x.to(device), m.to(device), y.to(device)
        m_pred, y_pred = model(x)
        loss = loss_fn(m_pred, y_pred, m, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} complete. Loss: {loss.item()}")

# 8. Evaluate
acc = test_accuracy(model, test_dl)

# 9. Real-time Prediction
def predict_image(path):
    model.eval()
    img = Image.open(path).convert('RGB')
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        _, pred = model(img)
        pred_label = (pred.item() > 0.5)
        print(f"\nPrediction for '{path}': {'REAL' if pred_label else 'FAKE'} ({pred.item():.2f})")

# 10. Try Real-time Image Prediction
predict_image('./data/images/fake_0001_00_02_03_99.jpg')
predict_image('./data/images/genuine_0001_00_00_02_481.jpg')
print(f"\nTest Accuracy: {acc * 100:.2f}%")

# Optional: Save model
# torch.save(model.state_dict(), "deep_pixbis_trained.pth")
