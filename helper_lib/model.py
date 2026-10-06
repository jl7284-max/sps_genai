import torch
import torch.nn as nn
import torch.nn.functional as F


NUM_CLASSES = 10


class FCNN(nn.Module):
    def __init__(self):
        super(FCNN, self).__init__()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 32 * 3, 200)
        self.fc2 = nn.Linear(200, 150)
        self.fc3 = nn.Linear(150, NUM_CLASSES)

    def forward(self, x):
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.softmax(self.fc3(x), dim=1)

        return x


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=3, padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2, stride=2
        )

        self.conv2 = nn.Conv2d(
            16, 32, kernel_size=3, padding=1
        )

        self.fc1 = nn.Linear(
            32 * 8 * 8, 128
        )

        self.fc2 = nn.Linear(
            128, 10
        )

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = x.view(-1, 32 * 8 * 8)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


class EnhancedCNN(nn.Module):
    def __init__(self):
        super(EnhancedCNN, self).__init__()

        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=3, padding=1
        )
        self.bn1 = nn.BatchNorm2d(16)

        self.pool = nn.MaxPool2d(
            kernel_size=2, stride=2
        )

        self.conv2 = nn.Conv2d(
            16, 32, kernel_size=3, padding=1
        )
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )
        self.bn3 = nn.BatchNorm2d(64)

        self.conv4 = nn.Conv2d(
            64, 128, kernel_size=3, padding=1
        )
        self.bn4 = nn.BatchNorm2d(128)

        self.fc1 = nn.Linear(
            128 * 2 * 2, 128
        )

        self.dropout = nn.Dropout(0.5)

        self.fc2 = nn.Linear(
            128, 10
        )

    def forward(self, x):
        x = self.pool(
            F.relu(self.bn1(self.conv1(x)))
        )

        x = self.pool(
            F.relu(self.bn2(self.conv2(x)))
        )

        x = self.pool(
            F.relu(self.bn3(self.conv3(x)))
        )

        x = self.pool(
            F.relu(self.bn4(self.conv4(x)))
        )

        x = x.view(-1, 128 * 2 * 2)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def get_model(model_name):
    if model_name == "FCNN":
        return FCNN()

    elif model_name == "CNN":
        return CNN()

    elif model_name == "EnhancedCNN":
        return EnhancedCNN()

    elif model_name == "Assignment2CNN":
        return Assignment2CNN()

    else:
        raise ValueError(
            "model_name must be one of: "
            "'FCNN', 'CNN', 'EnhancedCNN', 'Assignment2CNN'"
        )


class Assignment2CNN(nn.Module):
    def __init__(self):
        super(Assignment2CNN, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.fc1 = nn.Linear(
            32 * 16 * 16,
            100
        )

        self.fc2 = nn.Linear(
            100,
            10
        )

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))
        x = self.pool(x)

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x