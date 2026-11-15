import io

import torch
from PIL import Image

from helper_lib.model import get_model


class DiffusionImageGenerator:
    def __init__(
        self,
        model_path="assignment4_diffusion.pth",
        device="cpu"
    ):
        self.device = device

        self.model = get_model(
            "Diffusion"
        ).to(device)

        checkpoint = torch.load(
            model_path,
            map_location=device
        )

        self.model.network.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.ema_network.load_state_dict(
            checkpoint["ema_model_state_dict"]
        )

        self.model.normalizer_mean = checkpoint[
            "normalizer_mean"
        ]

        self.model.normalizer_std = checkpoint[
            "normalizer_std"
        ]

        self.model.eval()

    def generate_image(
        self,
        diffusion_steps=20
    ):
        with torch.no_grad():
            image = self.model.generate(
                num_images=1,
                image_size=64,
                diffusion_steps=diffusion_steps
            )[0]

        image = image.cpu()

        image = image.clamp(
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