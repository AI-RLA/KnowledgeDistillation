#### 23 Jul 2025
#### Knowledge Distillation of BirdNet

from dataloader import BirdCallDataset
from torch.utils.data import DataLoader
import torch.nn as nn
import logging
import config
from student import StudentModel
from teacher import TeacherModel
import torch
import multiprocessing as mp

# set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logging.info("Start | Knowledge Distillation of BirdNet")

if __name__ == "__main__":
    # perform data augmentation

    # instantiate student net
    logging.info("Creating Student Net")
    studentnet = StudentModel(
        input_dim=24064,
        hidden_dim=256,
        embedding_dim=1024,
        n_classes=len(config.mapping.keys()),
    )

    # intantiate teacher net
    logging.info("Creating Teacher Model Instance")
    teachernet = TeacherModel()

    logging.info("Creating Dataset Instance")
    dataset = BirdCallDataset()
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=1,
        collate_fn=BirdCallDataset.collate_fn,
    )

    logging.info("Creating Loss Function")
    # instantiate ce loss
    loss = nn.CrossEntropyLoss()

    logging.info("Creating Optimizer Object")
    optimizer = torch.optim.Adam(studentnet.parameters(), lr=1e-3)

    logging.info("Starting Training")
    for epoch in range(config.n_epochs):
        logging.info(f"Epoch Number {epoch}")

        for batch in loader:
            logging.info("Setting Gradients to Zero")
            optimizer.zero_grad()

            logging.info("Extracting Audio, Spectrogram and Label")
            audio_batch = batch["audio"]
            spec_batch = batch["spectrogram"]
            label = batch["label"]

            logging.info("Forward Pass to Student Net")
            student_logits, _ = studentnet.forward(spec_batch)

            logging.info("Forward Pass to Teacher Net")
            teacher_logits, _ = teachernet.forward(audio_batch)
            teacher_logits = torch.Tensor(teacher_logits)

            logging.info("Compute Loss")
            # compute loss
            error = loss(student_logits, teacher_logits)
            logging.info(f"Error {error}")

            logging.info("Backward Pass")
            # perform backward pass
            error.backward()

            logging.info("Optimizer Step")
            optimizer.step()