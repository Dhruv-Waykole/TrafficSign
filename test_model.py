import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from trafficsign_model import TrafficSignCNN

from random import Random
from textwrap import fill

import matplotlib.pyplot as plt

from predict_sign import SIGN_NAMES
from collections import Counter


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
    mistakes = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)

            for i, (true_idx, pred_idx) in enumerate(
                zip(labels.tolist(), predictions.tolist())
            ):
                if true_idx != pred_idx:
                    image_path, _ = test_dataset.samples[total + i]
                    mistakes.append((image_path, true_idx, pred_idx))

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    print(f"Test accuracy: {100 * correct / total:.2f}% ({correct}/{total} correct)")

    if not mistakes:
        print("No misclassified images to plot.")
        return

    idx_to_class_id = {
        idx: int(folder_name)
        for folder_name, idx in checkpoint["class_to_idx"].items()
    }
    confusion_pairs = Counter(
        (true_idx, pred_idx) for _, true_idx, pred_idx in mistakes
    )

    for (true_idx, pred_idx), count in confusion_pairs.most_common(15):
        true_name = SIGN_NAMES[idx_to_class_id[true_idx]]
        pred_name = SIGN_NAMES[idx_to_class_id[pred_idx]]
        print(f"{true_name} → {pred_name}: {count}")
    wrong_predictions = Counter(pred_idx for _, _, pred_idx in mistakes)

    print("\nPredicted classes for misclassified images:")
    for pred_idx, count in wrong_predictions.most_common():
        name = SIGN_NAMES[idx_to_class_id[pred_idx]]
        print(f"{name}: {count}")

    selected = Random(42).sample(mistakes, k=min(36, len(mistakes)))
    fig, axes = plt.subplots(6, 6, figsize=(18, 15))

    for ax in axes.flat:
        ax.axis("off")

    for ax, (image_path, true_idx, pred_idx) in zip(axes.flat, selected):
        true_name = SIGN_NAMES[idx_to_class_id[true_idx]]
        pred_name = SIGN_NAMES[idx_to_class_id[pred_idx]]

        with Image.open(image_path) as image:
            ax.imshow(image.convert("RGB"))

        ax.set_title(
            fill(f"True: {true_name}", width=30)
            + "\n"
            + fill(f"Predicted: {pred_name}", width=30),
            fontsize=9,
        )

    fig.suptitle(f"Misclassified test images ({len(selected)} of {len(mistakes)})")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    gallery_path = script_dir / "misclassified_gallery.png"
    fig.savefig(gallery_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {gallery_path}")


if __name__ == "__main__":
    main()