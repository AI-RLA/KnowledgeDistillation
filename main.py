#### 23 Jul 2025
#### Knowledge Distillation of BirdNet

from dataloader import BirdCallDataset

import torch
from torch.utils.data import DataLoader, random_split, DistributedSampler
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

from student import StudentModel

import logging
import config

# set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logging.info("Start | Knowledge Distillation of BirdNet")

if __name__ == "__main__":
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()

    # instantiate student net
    logging.info("Creating Student Net")
    studentnet = StudentModel(embedding_dim=1024, n_classes=config.n_classes)
    studentnet = DDP(studentnet, find_unused_parameters=True)

    logging.info("Creating Dataset Instance")
    dataset = BirdCallDataset()
    dataset_len = len(dataset)

    dataset_generator = torch.Generator().manual_seed(config.random_seed)
    train, test, val = random_split(dataset, [config.train, config.test, config.val], generator=dataset_generator)

    train_sampler = DistributedSampler(train, shuffle=True)
    val_sampler = DistributedSampler(val, shuffle=False)

    train_loader = DataLoader(train, batch_size=config.batch_size, sampler=train_sampler, num_workers=config.n_workers, collate_fn=BirdCallDataset.collate_fn)
    val_loader = DataLoader(val, batch_size=config.batch_size, sampler=val_sampler, num_workers=config.n_workers, collate_fn=BirdCallDataset.collate_fn)
    test_loader = DataLoader(test, batch_size=config.batch_size, shuffle=False, num_workers=config.n_workers, collate_fn=BirdCallDataset.collate_fn)

    logging.info("Creating Loss Function")
    # instantiate ce loss
    loss = nn.KLDivLoss(reduction="none")

    # log softmax function for soft labels for teacher
    log_softmax = nn.LogSoftmax(dim=-1)

    logging.info("Creating Optimizer Object")
    optimizer = torch.optim.Adam(studentnet.parameters(), lr=config.learning_rate)

    # best validation ever found
    best_val_error = float("inf")

    logging.info("Starting Training")
    for epoch in range(config.n_epochs):
        logging.info(f"Epoch Number {epoch}")
        train_sampler.set_epoch(epoch)

        sum_train_error = 0.0
        sum_weights = 0.0

        for train_batch in train_loader:
            logging.info("Train | Setting Gradients to Zero")
            optimizer.zero_grad()

            logging.info("Train | Extracting Audio, Spectrogram, Label and Teacher Logits")
            spec_batch = train_batch["spectrogram"]
            teacher_logits = train_batch["logits"]
            # normalize the logits and make then sum to one
            teacher_softlabels = teacher_logits / teacher_logits.sum(dim=-1, keepdim=True)

            logging.info("Train | Forward Pass to Student Net")
            student_logits, _ = studentnet.forward(spec_batch)
            student_softlabels = log_softmax(student_logits)

            # check if student logits have blown up
            if not torch.isfinite(student_logits).all():
                logging.error("Student Logits are Infinite")
                logging.error(student_logits)

            logging.info("Train | Compute Loss")
            # compute loss
            error = loss(student_softlabels, teacher_softlabels)
            # determine weights for the sample
            sample_weights = torch.Tensor(dataset.weights)[train_batch["label"]]
            # multiply by weights
            error = error.sum(dim=1) * sample_weights
            # sum error and weights for batch computation
            sum_train_error += error.sum().item()
            sum_weights += sample_weights.sum().item()
            # sum over classes and divide by weights (after the sum has been added for epochwise compute)
            error = error.sum() / sample_weights.sum()
            logging.info(f"Train | Error {error}")

            logging.info("Train | Backward Pass")
            # perform backward pass
            error.backward()

            logging.info("Train | Optimizer Step")
            optimizer.step()

        total_tensors = torch.tensor([sum_train_error, sum_weights])
        dist.all_reduce(total_tensors, op=dist.ReduceOp.SUM)
        sum_train_error, sum_weights = total_tensors.tolist()

        train_error = sum_train_error / sum_weights
        if rank == 0:
            logging.info(f"Train | Epoch: {epoch} Average Train Error: {train_error}")

        with torch.no_grad():
            sum_val_error = 0.0
            sum_weights = 0.0
            best_val_error = float("inf")

            for val_batch in val_loader:
                spec_batch = val_batch["spectrogram"]
                teacher_logits = val_batch["logits"]
                teacher_softlabels = teacher_logits / teacher_logits.sum(dim=-1, keepdim=True)

                logging.info("Val | Forward Pass to Student Net")
                student_logits, _ = studentnet.forward(spec_batch)
                student_softlabels = log_softmax(student_logits)

                # compute loss
                logging.info("Val | Compute Loss")
                error = loss(student_softlabels, teacher_softlabels)
                # determine weights for the sample
                sample_weights = torch.Tensor(dataset.weights)[val_batch["label"]]
                # multiply by weights
                error = error.sum(dim=1) * sample_weights
                # sum error and weights
                sum_val_error += error.sum().item()
                sum_weights += sample_weights.sum().item()

            total_tensors = torch.tensor([sum_val_error, sum_weights])
            dist.all_reduce(total_tensors, op=dist.ReduceOp.SUM)
            sum_val_error, sum_weights = total_tensors.tolist()

            val_error = sum_val_error / sum_weights
            if rank == 0:
                logging.info(f"Val | Epoch: {epoch} Average Val Error: {val_error}")

            # save best model to disk
            if val_error < 0.8:
                dist.barrier() # all ranks lock till save finishes
                if val_error * 0.9 < best_val_error:
                    if rank == 0:
                        best_val_error = val_error
                        logging.info(f"Saving Model to Disk")
                        torch.save(studentnet.module.state_dict(), config.model_file_name)
                dist.barrier() # all ranks released

    dist.destroy_process_group()

logging.info("Training Over")