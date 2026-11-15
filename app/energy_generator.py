import io

import torch
from PIL import Image

from helper_lib.model import get_model
from helper_lib.generator import generate_energy_samples


class EnergyImageGenerator:
    def __init__(
        self,
        model_path="assignment4_energy.pth",
        device="cpu"
    ):
        self.device = device

        self.model = get_model(
            "Energy"
        ).to(device)

        state_dict = torch.load(
            model_path,
            map_location=device
        )

        self.model.load_state_dict(
            state_dict
        )

        self.model.eval()

    def generate_image(
        self,
        steps=20,
        step_size=10.0,
        noise_std=0.005
    ):
        image = generate_energy_samples(
            model=self.model,
            device=self.device,
            num_samples=1,
            image_size=64,
            steps=steps,
            step_size=step_size,
            noise_std=noise_std
        )[0]

        image = image.cpu()

        image = (
            (image + 1.0) / 2.0
        ).clamp(
            0.0,
            1.0
        )

        image = (
            image
            .permute(1, 2, 0)
            .numpy()
            * 255
        ).astype("uint8")

        pil_image = Image.fromarray(
            image
        )

        buffer = io.BytesIO()

        pil_image.save(
            buffer,
            format="PNG"
        )

        buffer.seek(0)

        return buffer