import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from trafficsign_model import TrafficSignCNN


class TrafficSignTestDataset(Dataset):
    def __init__(self, dataset_dir, transform, class_to_idx):
        self.transform = transform
        self.samples = []

        with (dataset_dir / "Test.csv").open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                image_path = dataset_dir / row["Path"]
                class_index = class_to_idx[row["ClassId"].strip()]
                self.samples.append((image_path, class_index))

        if not self.samples:
            raise ValueError("Test.csv contains no test images.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return image_tensor, label


def main():
    script_dir = Path(__file__).resolve().parent
    dataset_dir = Path("/home/dhruv/Desktop/GTSRB/archive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        script_dir / "traffic_sign_cnn.pt",
        map_location="cpu",
        weights_only=True,
    )

    model = TrafficSignCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])

    test_dataset = TrafficSignTestDataset(
        dataset_dir, transform, checkpoint["class_to_idx"]
    )
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    print(f"Test accuracy: {100 * correct / total:.2f}% ({correct}/{total} correct)")


if __name__ == "__main__":
    main()