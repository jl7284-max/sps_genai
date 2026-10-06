import io
import torch
from PIL import Image
from torchvision import transforms

from helper_lib.model import get_model


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


class ImageClassifier:
    def __init__(
        self,
        model_path="assignment2_cnn.pth",
        device="cpu"
    ):
        self.device = device

        self.model = get_model("Assignment2CNN")
        self.model.load_state_dict(
            torch.load(
                model_path,
                map_location=device
            )
        )

        self.model.to(device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616)
            )
        ])

    def predict(self, image_bytes):
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            predicted_index = outputs.argmax(dim=1).item()

        return {
            "class_id": predicted_index,
            "class_name": CIFAR10_CLASSES[predicted_index]
        }