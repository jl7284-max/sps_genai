import math
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid


def generate_vae_samples(
    model,
    device="cpu",
    num_samples=10
):
    ...
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        z = torch.randn(
            num_samples,
            2,
            device=device
        )

        generated_images = model.decoder(z)

    cols = 5
    rows = math.ceil(num_samples / cols)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(10, 2 * rows)
    )

    axes = axes.flatten()

    for i in range(num_samples):
        image = generated_images[i].cpu()

        axes[i].imshow(
            image.squeeze(),
            cmap="gray"
        )
        axes[i].axis("off")

    for i in range(num_samples, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()

    return generated_images

import math
import matplotlib.pyplot as plt
import torch

from torchvision.utils import make_grid


def generate_gan_samples(
    model,
    device="cpu",
    num_samples=10
):
    model = model.to(device)
    model.eval()

    z_dim = 100

    with torch.no_grad():
        noise = torch.randn(
            num_samples,
            z_dim,
            1,
            1,
            device=device
        )

        generated_images = model.generator(noise)

    grid = make_grid(
        generated_images.cpu(),
        nrow=5,
        normalize=True
    )

    plt.figure(figsize=(10, 6))

    plt.imshow(
        grid.permute(1, 2, 0)
    )

    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return generated_images

def generate_diffusion_samples(
    model,
    device="cpu",
    num_samples=10,
    diffusion_steps=100
):
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        generated_images = model.generate(
            num_images=num_samples,
            image_size=64,
            diffusion_steps=diffusion_steps
        )

    grid = make_grid(
        generated_images.cpu(),
        nrow=5,
        normalize=True
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.imshow(
        grid.permute(
            1,
            2,
            0
        )
    )

    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return generated_images

def generate_energy_samples(
    model,
    device="cpu",
    num_samples=10,
    image_size=64,
    steps=60,
    step_size=10.0,
    noise_std=0.005
):
    model = model.to(device)
    model.eval()

    # Freeze model parameters during sampling
    for param in model.parameters():
        param.requires_grad_(False)

    # Start from random noise
    images = torch.empty(
        num_samples,
        3,
        image_size,
        image_size,
        device=device
    ).uniform_(-1.0, 1.0)

    for _ in range(steps):

        # Add a small amount of noise
        with torch.no_grad():
            noise = (
                torch.randn_like(images)
                * noise_std
            )

            images = (
                images + noise
            ).clamp(
                -1.0,
                1.0
            )

        # We want gradients with respect
        # to the image pixels
        images.requires_grad_(True)

        energy = model(images)

        gradients = torch.autograd.grad(
            outputs=energy.sum(),
            inputs=images
        )[0]

        gradients = gradients.clamp(
            -0.03,
            0.03
        )

        with torch.no_grad():
            images = (
                images
                - step_size * gradients
            ).clamp(
                -1.0,
                1.0
            )

        images = images.detach()

    # Turn model gradients back on
    for param in model.parameters():
        param.requires_grad_(True)

    return images