import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from trafficsign_model import TrafficSignCNN


SIGN_NAMES = [
    "Speed limit of 20 km/h",              # 0
    "Speed limit of 30 km/h",
    "Speed limit of 50 km/h",
    "Speed limit of 60 km/h",
    "Speed limit of 70 km/h",
    "Speed limit of 80 km/h",
    "End of the 80 km/h speed limit",
    "Speed limit of 100 km/h",
    "Speed limit of 120 km/h",
    "Overtaking prohibited",
    "Overtaking prohibited for vehicles over 3.5 tonnes",  # 10
    "Priority at the next intersection",
    "Priority road",
    "Give way",
    "Stop",
    "Closed to all vehicles",
    "Vehicles over 3.5 tonnes prohibited",
    "No entry",
    "General hazard",
    "Sharp bend to the left",
    "Sharp bend to the right",             # 20
    "Two bends ahead",
    "Uneven road",
    "Slippery surface",
    "Road narrows on the right",
    "Roadworks ahead",
    "Traffic lights ahead",
    "Pedestrians ahead",
    "Children crossing",
    "Bicycle crossing",
    "Risk of ice or snow",                 # 30
    "Wild animals may cross",
    "End of speed and overtaking restrictions",
    "Must turn right ahead",
    "Must turn left ahead",
    "Go straight only",
    "Go straight or turn right",
    "Go straight or turn left",
    "Pass on the right",
    "Pass on the left",
    "Roundabout",                         # 40
    "End of the overtaking ban",
    "End of the overtaking ban for vehicles over 3.5 tonnes",
]


def main():
    

    image_path = Path("/home/dhruv/Downloads/sign4.jpeg")

    checkpoint_path = Path(__file__).resolve().parent / "traffic_sign_cnn.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model = TrafficSignCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Use the same preprocessing as training and testing.
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    
    with Image.open(image_path) as image:
       image = image.convert("RGB")
       width, height = image.size

       # Use 85% of the shorter side as the crop size.
       side = max(1, int(min(width, height) * 0.85))
       left = (width - side) // 2
       top = (height - side) // 2

       sign = image.crop((left, top, left + side, top + side))
       sign.save("crop_preview.png")
       image_batch = transform(sign).unsqueeze(0)     
        

    with torch.no_grad():
        predicted_index = model(image_batch).argmax(dim=1).item()

    idx_to_class_id = {
        index: int(folder_name)
        for folder_name, index in checkpoint["class_to_idx"].items()
    }
    class_id = idx_to_class_id[predicted_index]
    print(f"Predicted traffic sign: {SIGN_NAMES[class_id]}")


if __name__ == "__main__":
    main()