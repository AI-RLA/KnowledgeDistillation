#### 23 Jul 2025
#### Knowledge Distillation of BirdNet

from dataloader import BirdCallDataset

import torch
from torch.utils.data import DataLoader, random_split, DistributedSampler
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from torchaudio import transforms as T

from student import StudentModel

import matplotlib.pyplot as plt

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

    logging.info("Creating Tensorboard Writer")
    writer = SummaryWriter(log_dir=config.log_dir)

    # instantiate student net
    logging.info("Creating Student Net")
    studentnet = StudentModel(embedding_dim=1280, n_classes=config.n_classes)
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

    logging.info("Creating KD Loss Function")
    # instantiate kd loss
    kl_loss = nn.KLDivLoss(reduction="none")

    logging.info("Creating Cosine Loss Function")
    # instantiate cosine loss for embeddings
    cosine_loss = nn.CosineSimilarity()

    logging.info("Creating Cross Entropy Loss Function")
    # instantiate cross entropy loss
    cross_entropy_loss = nn.CrossEntropyLoss(reduction="none")

    # log softmax function for soft labels for teacher
    log_softmax = nn.LogSoftmax(dim=-1)

    logging.info("Creating Optimizer Object")
    optimizer = torch.optim.AdamW(studentnet.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    logging.info("Creating LR Scheduler")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=100, T_mult=1, eta_min=1e-5)

    logging.info("Creating Freq and Time Mask")
    freq_mask = T.FrequencyMasking(freq_mask_param=16)
    time_mask = T.TimeMasking(time_mask_param=60)

    # best validation ever found
    best_val_error = float("inf")

    # global step counter across batch and epoch (used for gradient logging)
    global_step = 0

    logging.info("Starting Training")
    for epoch in range(config.n_epochs):
        logging.info(f"Epoch Number {epoch}")
        train_sampler.set_epoch(epoch)

        sum_train_error = 0.0
        sum_weights = 0.0

        for train_batch in train_loader:
            world_size = dist.get_world_size()
            if rank == 0:
                logging.info(f"batch_size={config.batch_size} | world_size={world_size} | effective_global_batch={config.batch_size * world_size}")

            logging.info("Train | Setting Gradients to Zero")
            optimizer.zero_grad()

            logging.info("Train | Extracting Audio, Spectrogram, Label and Teacher Logits")
            spec_batch = train_batch["spectrogram"]
            spec_batch = freq_mask(time_mask(spec_batch))
            teacher_logits = train_batch["logits"]
            # normalize the logits and make then sum to one
            teacher_softlabels = teacher_logits / teacher_logits.sum(dim=-1, keepdim=True)
            teacher_embeddings = train_batch["embeddings"]

            logging.info("Train | Forward Pass to Student Net")
            student_logits, student_embeddings = studentnet.forward(spec_batch)
            student_softlabels = log_softmax(student_logits)

            # check if student logits have blown up
            if not torch.isfinite(student_logits).all():
                logging.error("Student Logits are Infinite")
                logging.error(student_logits)

            logging.info("Train | Compute KD Loss")
            # compute loss
            kl_error = kl_loss(student_softlabels, teacher_softlabels)
            # determine weights for the sample
            sample_weights = torch.Tensor(dataset.weights)[train_batch["label"]]
            # multiply by weights
            kl_error = kl_error.sum(dim=1) * sample_weights
            # sum error and weights for batch computation
            sum_train_error += kl_error.sum().item()
            sum_weights += sample_weights.sum().item()
            # sum over classes and divide by weights (after the sum has been added for epochwise compute)
            kl_error = kl_error.sum() / sample_weights.sum()
            logging.info(f"Train | KD Logit Error {kl_error}")

            logging.info("Train | Compute Cosine Loss")
            cosine_error = 1 - cosine_loss(student_embeddings, teacher_embeddings)
            cosine_error = cosine_error * sample_weights
            cosine_error = cosine_error.sum() / sample_weights.sum()
            logging.info(f"Train | Embeddings Cosine Error {cosine_error}")

            logging.info("Train | Compute Cross Entropy Loss")
            ce_loss = cross_entropy_loss(student_logits, train_batch["label"])
            ce_loss = ce_loss * sample_weights
            ce_loss = ce_loss.sum() / sample_weights.sum()
            logging.info(f"Train | Cross Entropy Loss {ce_loss}")

            logging.info("Train | Compute Total Loss")
            total_error = config.kl_loss_weight * kl_error + config.embedding_loss_weight * cosine_error + config.ce_loss_weight * ce_loss
            logging.info(f"Train | Total Error {total_error}")

            logging.info("Train | Backward Pass")
            # perform backward pass
            total_error.backward()

            # use the clipping function to only extract the gradient norm (not clip it) and log on tensorboard
            grad_norm = torch.nn.utils.clip_grad_norm_(studentnet.parameters(), max_norm=float("inf"))
            if rank == 0:
                writer.add_scalar("GradNorm/train", grad_norm, global_step)
            global_step += 1

            logging.info("Train | Optimizer Step")
            optimizer.step()

        total_tensors = torch.tensor([sum_train_error, sum_weights])
        dist.all_reduce(total_tensors, op=dist.ReduceOp.SUM)
        sum_train_error, sum_weights = total_tensors.tolist()

        train_error = sum_train_error / sum_weights
        if rank == 0:
            logging.info(f"Train | Epoch: {epoch} Average Train Error: {train_error}")
            writer.add_scalar("Loss/train", train_error, epoch)

        # switching model to eval mode
        studentnet.eval()

        with torch.no_grad():
            sum_val_error = 0.0
            sum_weights = 0.0

            # accuracy metric placeholder
            tp = torch.zeros(config.n_classes)
            fp = torch.zeros(config.n_classes)
            fn = torch.zeros(config.n_classes)
            confusion = torch.zeros(config.n_classes, config.n_classes, dtype=torch.long)

            for val_batch in val_loader:
                spec_batch = val_batch["spectrogram"]
                teacher_logits = val_batch["logits"]
                teacher_embeddings = val_batch["embeddings"]
                teacher_softlabels = teacher_logits / teacher_logits.sum(dim=-1, keepdim=True)

                logging.info("Val | Forward Pass to Student Net")
                student_logits, student_embeddings = studentnet.forward(spec_batch)
                student_softlabels = log_softmax(student_logits)

                logging.info("Val | Computing Accuracy Metrics")
                preds = student_logits.argmax(dim=1)
                true = val_batch["label"]

                # determine confusion matrix
                indices = true * config.n_classes + preds
                confusion += torch.bincount(indices, minlength=config.n_classes ** 2).reshape(config.n_classes, config.n_classes)

                # accuracy metric computation
                for c in range(config.n_classes):
                    tp[c] += ((preds == c) & (true == c)).sum()
                    fp[c] += ((preds == c) & (true != c)).sum()
                    fn[c] += ((preds != c) & (true == c)).sum()

                # compute loss
                logging.info("Val | Compute KD Loss")
                kl_error = kl_loss(student_softlabels, teacher_softlabels)
                # determine weights for the sample
                sample_weights = torch.Tensor(dataset.weights)[val_batch["label"]]
                # multiply by weights
                kl_error = kl_error.sum(dim=1) * sample_weights
                # sum weights
                sum_weights += sample_weights.sum().item()

                logging.info("Val | Compute Cosine Loss")
                cosine_error = 1 - cosine_loss(student_embeddings, teacher_embeddings)
                cosine_error = cosine_error * sample_weights

                logging.info("Val | Compute Total Loss")
                total_error = kl_error + config.embedding_loss_weight * cosine_error
                logging.info(f"Val | Total Error {total_error}")

                # sum raw kl and cosine scores
                sum_val_error += kl_error.sum().item() + config.embedding_loss_weight * cosine_error.sum().item()

            logging.info("Val | Accumulating Error Tensors")
            total_tensors = torch.tensor([sum_val_error, sum_weights])
            dist.all_reduce(total_tensors, op=dist.ReduceOp.SUM)
            sum_val_error, sum_weights = total_tensors.tolist()

            # plot confusion matrix
            dist.all_reduce(confusion, op=dist.ReduceOp.SUM)
            fig, ax = plt.subplots(figsize=(6, 6))
            im = ax.imshow(confusion.numpy(), cmap="Blues")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_xticks(range(config.n_classes))
            ax.set_yticks(range(config.n_classes))
            fig.colorbar(im)
            writer.add_figure("ConfusionMatrix", fig, epoch)
            plt.close(fig)

            logging.info("Val | Accumulating Error Tensors")
            dist.all_reduce(tp, op=dist.ReduceOp.SUM)
            dist.all_reduce(fp, op=dist.ReduceOp.SUM)
            dist.all_reduce(fn, op=dist.ReduceOp.SUM)
            # add a small number to avoid 0/0
            precision = tp / (tp + fp + 1e-12)
            recall = tp / (tp + fn + 1e-12)
            f1 = 2 * precision * recall / (precision + recall + 1e-12)
            macro_f1 = f1.mean().item()

            val_error = sum_val_error / sum_weights
            scheduler.step()

            if rank == 0:
                logging.info(f"Val | Epoch: {epoch} Average Val Error: {val_error}")
                writer.add_scalar("Loss/val", val_error, epoch)
                writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

                writer.add_scalar("F1/macro", macro_f1, epoch)

                for c in range(config.n_classes):
                    writer.add_scalar(f"F1/class_{c}", f1[c].item(), epoch)
                    writer.add_scalar(f"Precision/class_{c}", precision[c].item(), epoch)
                    writer.add_scalar(f"Recall/class_{c}", recall[c].item(), epoch)

            # save best model to disk
            if val_error < 1.:
                dist.barrier() # all ranks lock till save finishes
                if val_error * 0.9 < best_val_error:
                    if rank == 0:
                        best_val_error = val_error
                        logging.info(f"Saving Model to Disk")
                        torch.save(studentnet.module.state_dict(), config.model_file_name)
                dist.barrier() # all ranks released

            if rank == 0:
                writer.close()

    logging.info("Training Over")

    logging.info("Testing Model")
    with torch.no_grad():
        # accuracy metrics placeholder
        tp = torch.zeros(config.n_classes)
        fp = torch.zeros(config.n_classes)
        fn = torch.zeros(config.n_classes)
        confusion = torch.zeros(config.n_classes, config.n_classes, dtype=torch.long)

        for test_batch in test_loader:
            spec_batch = test_batch["spectrogram"]

            logging.info("Test | Forward Pass to Student Net")
            student_logits, _ = studentnet.forward(spec_batch)

            logging.info("Test | Computing Accuracy Metrics")
            preds = student_logits.argmax(dim=1)
            true = test_batch["label"]

            # determine confusion matrix
            indices = true * config.n_classes + preds
            confusion += torch.bincount(indices, minlength=config.n_classes ** 2).reshape(config.n_classes, config.n_classes)

            # accuracy metric computation
            for c in range(config.n_classes):
                tp[c] += ((preds == c) & (true == c)).sum()
                fp[c] += ((preds == c) & (true != c)).sum()
                fn[c] += ((preds != c) & (true == c)).sum()

        # plot confusion matrix
        dist.all_reduce(confusion, op=dist.ReduceOp.SUM)
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(confusion.numpy(), cmap="Blues")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(config.n_classes))
        ax.set_yticks(range(config.n_classes))
        fig.colorbar(im)
        writer.add_figure("Test/ConfusionMatrix", fig, epoch)
        plt.close(fig)

        logging.info("Test | Accumulating Error Tensors")
        # add a small number to avoid 0/0
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        macro_f1 = f1.mean().item()

        if rank == 0:
            for c in range(config.n_classes):
                writer.add_scalar(f"Test/F1/class_{c}", f1[c].item(), epoch)
                writer.add_scalar(f"Test/Precision/class_{c}", precision[c].item(), epoch)
                writer.add_scalar(f"Test/Recall/class_{c}", recall[c].item(), epoch)

    dist.destroy_process_group()

logging.info("Training Over")