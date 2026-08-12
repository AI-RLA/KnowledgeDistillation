import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class StudentModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, embedding_dim, n_classes):
        """
        Constructor for Student NN
        """

        logging.info("Student Model Constructor")

        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, hidden_dim)
        self.layer4 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()

        self.classifier_head = nn.Linear(hidden_dim, n_classes)
        self.embedding_head = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x):
        logging.info("Running Student Forward Function")
        x = x.flatten(start_dim=1)
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        x = self.relu(self.layer4(x))

        logits = self.classifier_head(x)
        embedding = self.embedding_head(x)

        return logits, embedding
