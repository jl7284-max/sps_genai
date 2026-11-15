import torch
from torchvision import datasets, transforms

import os

from PIL import Image
from torch.utils.data import Dataset

class CustomImageDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform

        self.image_files = [
            file_name
            for file_name in os.listdir(image_dir)
            if file_name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(
            self.image_dir,
            self.image_files[idx]
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, 0

def get_data_loader(
    data_dir,
    batch_size=32,
    train=True,
    dataset_name="CIFAR10"
):
    if dataset_name == "CIFAR10":
        transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5, 0.5, 0.5),
                (0.5, 0.5, 0.5)
            )
        ])

        dataset = datasets.CIFAR10(
            root=data_dir,
            train=train,
            download=True,
            transform=transform
        )

    elif dataset_name == "FashionMNIST":
        transform = transforms.Compose([
            transforms.Pad(2),
            transforms.ToTensor()
        ])

        dataset = datasets.FashionMNIST(
            root=data_dir,
            train=train,
            download=True,
            transform=transform
        )

    elif dataset_name == "GAN":
        transform = transforms.Compose([
            transforms.Resize(128),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5]
            )
        ])

        dataset = CustomImageDataset(
            image_dir=data_dir,
            transform=transform
        )

    elif dataset_name == "Flowers102":
        transform = transforms.Compose([
            transforms.CenterCrop(340),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

        split = "train" if train else "val"

        dataset = datasets.Flowers102(
            root=data_dir,
            split=split,
            download=True,
            transform=transform
        )

    elif dataset_name == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.1307,), (0.3081,)
            )
        ])

        dataset = datasets.MNIST(
            root=data_dir,
            train=train,
            download=True,
            transform=transform
        )

    else:
        raise ValueError(
            "dataset_name must be one of: "
            "'CIFAR10', 'FashionMNIST', 'GAN', 'Flowers102', 'MNIST'"
        )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train
    )

    return loader