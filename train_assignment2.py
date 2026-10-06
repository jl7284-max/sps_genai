import torch
import torch.nn as nn
import torch.optim as optim

from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_model
from helper_lib.evaluator import evaluate_model
from helper_lib.utils import save_model


device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Using device: {device}")


train_loader = get_data_loader(
    "data",
    batch_size=64,
    train=True
)

test_loader = get_data_loader(
    "data",
    batch_size=64,
    train=False
)


model = get_model("Assignment2CNN")

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


trained_model = train_model(
    model,
    train_loader,
    criterion,
    optimizer,
    device=device,
    epochs=1
)


avg_loss, accuracy = evaluate_model(
    trained_model,
    test_loader,
    criterion,
    device=device
)


save_model(
    trained_model,
    "assignment2_cnn.pth"
)