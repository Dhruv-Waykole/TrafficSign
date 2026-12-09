import torch
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch import nn
from trafficsign_model import TrafficSignCNN
# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((32, 32)), #resizes every image to height and width 32
    transforms.ToTensor(), #converts the images into a python tensor, b4 conversion pixel values are b/w 0 to 255 and after converstion 0 and 1 and changes image format to Channels × Height × Width from hxwxc
    transforms.Normalize( 
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])

# Dataset paths
train_path = "/home/dhruv/Desktop/GTSRB/archive/dataset_split/train"
val_path = "/home/dhruv/Desktop/GTSRB/archive/dataset_split/val"



# Load datasets
train_dataset = datasets.ImageFolder( #ImageFolder automatically:
                                      #1. Reads the numbered class folders.
                                      #2. Loads images from each folder.
                                      #3. Assigns a label based on the folder name.
                                      #4. Applies your preprocessing transformations
    root=train_path,
    transform=transform
)

val_dataset = datasets.ImageFolder(
    root=val_path,
    transform=transform
)
if len(train_dataset.classes) != 43:
    raise ValueError("Expected 43 classes in the training dataset.")

if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("Training and validation class mappings must match.")
# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64, #batch -->Instead of passing one image at a time to the CNN, we pass a group of images.
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

class TrafficSignCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            #first convolutional layer

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            #second convolutional layer
 
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 43),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TrafficSignCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
num_epochs = 20

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(num_epochs):
    # Training
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()              # Clear gradients from the previous batch
        logits = model(images)             # Forward propagation
        loss = criterion(logits, labels)   # Compare scores with the correct labels
        loss.backward()                    # Backpropagation
        optimizer.step()                   # Update the model weights

        batch_size = labels.size(0)
        train_loss_sum += loss.item() * batch_size
        train_correct += (logits.argmax(dim=1) == labels).sum().item()
        train_count += batch_size

    train_losses.append(train_loss_sum / train_count)
    train_accuracies.append(100 * train_correct / train_count)

    # Validation
    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_count = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            val_loss_sum += loss.item() * batch_size
            val_correct += (logits.argmax(dim=1) == labels).sum().item()
            val_count += batch_size

    val_losses.append(val_loss_sum / val_count)
    val_accuracies.append(100 * val_correct / val_count)

    print(
        f"Epoch {epoch + 1:02d}/{num_epochs} | "
        f"Train loss {train_losses[-1]:.4f} | "
        f"Val loss {val_losses[-1]:.4f} | "
        f"Train accuracy {train_accuracies[-1]:.2f}% | "
        f"Val accuracy {val_accuracies[-1]:.2f}%"
    )

    if epoch > 0:
        print(
            f"  Change from previous epoch | "
            f"Train loss {train_losses[-1] - train_losses[-2]:+.4f} | "
            f"Val loss {val_losses[-1] - val_losses[-2]:+.4f} | "
            f"Train accuracy {train_accuracies[-1] - train_accuracies[-2]:+.2f} pp | "
            f"Val accuracy {val_accuracies[-1] - val_accuracies[-2]:+.2f} pp"
        )

output_dir = Path(__file__).resolve().parent
epochs = range(1, num_epochs + 1)
checkpoint_path = output_dir / "traffic_sign_cnn.pt"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_to_idx": train_dataset.class_to_idx,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
    },
    checkpoint_path,
)

print(f"Saved model and metrics to {checkpoint_path}")
plots = [
    (train_losses, val_losses, "Cross-entropy loss", "training_loss.png"),
    (train_accuracies, val_accuracies, "Accuracy (%)", "training_accuracy.png"),
]

for train_values, val_values, ylabel, filename in plots:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_values, label="Training")
    ax.plot(epochs, val_values, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(epochs))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = output_dir / filename
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")
