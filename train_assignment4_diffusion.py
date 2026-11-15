import torch
import torch.nn as nn

from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using device: {device}")


train_loader = get_data_loader(
    "data",
    batch_size=64,
    train=True,
    dataset_name="CIFAR10"
)


model = get_model(
    "Diffusion"
).to(device)


optimizer = torch.optim.AdamW(
    model.network.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)


criterion = nn.L1Loss()


trained_model = train_diffusion(
    model=model,
    data_loader=train_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    epochs=1
)


torch.save(
    {
        "model_state_dict":
            trained_model.network.state_dict(),

        "ema_model_state_dict":
            trained_model.ema_network.state_dict(),

        "normalizer_mean":
            trained_model.normalizer_mean,

        "normalizer_std":
            trained_model.normalizer_std
    },
    "assignment4_diffusion.pth"
)


print(
    "Diffusion model saved to "
    "assignment4_diffusion.pth"
)