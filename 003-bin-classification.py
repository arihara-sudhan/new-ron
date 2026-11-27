from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(7)

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder("image_dataset/train", transform=transform)
loader = DataLoader(dataset, batch_size=len(dataset))
images, labels = next(iter(loader))
targets = (labels == dataset.class_to_idx["ari"]).float()  # Ari = 1, Harry = 0


class AriHarryMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 64 * 64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, images):
        return self.layers(images).squeeze(1)


model = AriHarryMLP()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(20):
    optimizer.zero_grad()
    probabilities = torch.sigmoid(model(images))
    loss = loss_fn(probabilities, targets)
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        predictions = probabilities >= 0.5
        accuracy = (predictions == targets.bool()).float().mean().item()

    print(f"Epoch {epoch + 1:2d} | MSE loss {loss.item():.6g} | Train accuracy {accuracy:.1%}")


test_dataset = datasets.ImageFolder("image_dataset/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
test_images, test_labels = next(iter(test_loader))
test_targets = test_labels == test_dataset.class_to_idx["ari"]

model.eval()
with torch.no_grad():
    test_probabilities = torch.sigmoid(model(test_images))
    test_predictions = test_probabilities >= 0.5
    test_correct = (test_predictions == test_targets).sum().item()

print(f"Test accuracy {test_correct / len(test_dataset):.1%} "
      f"({test_correct}/{len(test_dataset)})")


model_path = Path("models") / "ari_harry_mlp.pth"
model_path.parent.mkdir(exist_ok=True)
torch.save(model.state_dict(), model_path)
print(f"Saved model weights to {model_path}")
