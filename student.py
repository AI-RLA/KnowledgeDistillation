import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

class ConvBlock(nn.Module):
    def __init__ (self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)

        return x

class StudentModel(nn.Module):
    def __init__(self, embedding_dim, n_classes):
        """
        Constructor for Student NN
        """

        logging.info("Student Model Constructor")

        super().__init__()
        self.convblock1 = ConvBlock(1, 8)
        self.convblock2 = ConvBlock(8, 16)
        self.convblock3 = ConvBlock(16, 32)
        self.convblock4 = ConvBlock(32, 64)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

        self.classifier_head = nn.Linear(64, n_classes)
        self.embedding_head = nn.Linear(64, embedding_dim)

    def forward(self, x):
        logging.info("Running Student Forward Function")

        x = x.unsqueeze(1)

        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.convblock3(x)
        x = self.convblock4(x)

        x = self.adaptive_avg_pool(x)
        x = self.flatten(x)

        logits = self.classifier_head(x)
        embedding = self.embedding_head(x)

        return logits, embedding