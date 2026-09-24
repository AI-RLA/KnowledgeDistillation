import torch.nn as nn
import logging
import config

logger = logging.getLogger(__name__)

class ResidualBlock(nn.Module):
    def __init__ (self, in_channels, out_channels, stride=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        if (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x):
        # save x for residual connection before computation
        identity = x

        # first conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        # second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        # add residual output
        x = x + self.shortcut(identity)
        x = self.relu(x)

        return x

class StudentModel(nn.Module):
    def __init__(self, embedding_dim, n_classes):
        """
        Constructor for Student NN
        """

        logging.info("Student Model Constructor")

        super().__init__()
        self.resblock1 = ResidualBlock(1, 8)
        self.resblock2 = ResidualBlock(8, 16)
        self.resblock3 = ResidualBlock(16, 32)
        self.resblock4 = ResidualBlock(32, 64)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(config.dropout)

        self.classifier_head = nn.Linear(64, n_classes)
        self.embedding_head = nn.Linear(64, embedding_dim)

    def forward(self, x):
        logging.info("Running Student Forward Function")

        x = x.unsqueeze(1)

        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.resblock4(x)

        x = self.adaptive_avg_pool(x)
        x = self.flatten(x)

        x = self.dropout(x)

        logits = self.classifier_head(x)
        embedding = self.embedding_head(x)

        return logits, embedding

if __name__ == "__main__":
    import torch

    testnet = StudentModel(embedding_dim=1280, n_classes=9)
    sample_input = torch.randn(1, 64, 376)

    out = testnet.forward(sample_input)
    print(out[0].shape)
    print(out[1].shape)