import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from models.hybrid_cnn import HybridCNN
from utils.train import train_model
from utils.evaluate import evaluate_model
from utils.prune import apply_pruning

# Dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=False, transform=transform)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=False, transform=transform)

testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

# Model
model = HybridCNN()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train
train_model(model, trainloader, criterion, optimizer, epochs=5)

# Show learned alpha
print("Learned alpha:", model.fc1.alpha.item())

# Evaluate before pruning
print("Before Pruning:")
evaluate_model(model, testloader)

# Apply pruning on MAC part only
apply_pruning(model.fc1.mac, amount=0.5)

print("After 50% Pruning:")
evaluate_model(model, testloader)
