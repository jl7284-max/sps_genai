import torch

from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_energy


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using device: {device}")


# -------------------------
# CIFAR-10 Data
# -------------------------

train_loader = get_data_loader(
    "data",
    batch_size=64,
    train=True,
    dataset_name="CIFAR10"
)


# -------------------------
# Energy Model
# -------------------------

model = get_model(
    "Energy"
).to(device)


# -------------------------
# Optimizer
# -------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)


# -------------------------
# Train
# -------------------------

trained_model = train_energy(
    model=model,
    data_loader=train_loader,
    optimizer=optimizer,
    device=device,
    epochs=1,
    sample_steps=2,
    step_size=10.0,
    noise_std=0.005
)


# -------------------------
# Save checkpoint
# -------------------------

torch.save(
    trained_model.state_dict(),
    "assignment4_energy.pth"
)

print(
    "Energy model saved to "
    "assignment4_energy.pth"
)