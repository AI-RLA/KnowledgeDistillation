import config
from torch.utils.data import Dataset
from torch import from_numpy, tensor, long, stack
import numpy as np
from pathlib import Path
import logging
import soundfile as sf

logger = logging.getLogger(__name__)


class BirdCallDataset(Dataset):
    def __init__(self):
        (
            spectrogram_filepaths,
            audio_filepaths,
            labels,
            teacher_logits,
            teacher_embeddings,
            weights
        ) = self._index_files()

        self.spectrograms = spectrogram_filepaths
        self.audio = audio_filepaths
        self.labels = labels
        self.teacher_logits = teacher_logits
        self.teacher_embeddings = teacher_embeddings
        self.weights = weights

    def _index_files(self):
        # load teacher outputs once; keys say which recording each row belongs to
        logging.info("Read Teacher Outputs from Disk")
        teacher = np.load(config.teacher_outputs_path)
        teacher_keys = teacher["keys"]
        all_logits = teacher["logits"]
        all_embeddings = teacher["embeddings"].squeeze(1)

        if len(set(teacher_keys)) != len(teacher_keys):
            raise Exception("Duplicate keys in teacher outputs")
        row_of = {key: row for row, key in enumerate(teacher_keys)}

        spectrogram_filepaths = []
        audio_filepaths = []
        labels = []
        rows = []
        missing_teacher = 0
        missing_spectrogram = 0

        # traverse all the birdnames
        for idx, bird in enumerate(config.mapping.keys()):
            logging.info("Processing Bird: " + bird)
            spectrogram_folder = Path(config.spectrogram_parent_dir + bird)
            audio_folder = Path(config.audio_parent_dir + bird + "/audio/")

            for audio in sorted(audio_folder.iterdir()):
                key = f"{bird}/{audio.stem}"
                # spectrogram path is derived from the audio file, never listed separately
                spectrogram = spectrogram_folder / (audio.stem + ".npy")

                if key not in row_of:
                    missing_teacher += 1
                    continue
                if not spectrogram.exists():
                    missing_spectrogram += 1
                    continue

                spectrogram_filepaths.append(spectrogram)
                audio_filepaths.append(audio)
                labels.append(idx)
                rows.append(row_of[key])

        logging.info(f"Matched {len(rows)} samples | no teacher output: {missing_teacher} | no spectrogram: {missing_spectrogram}")

        rows = np.array(rows)
        teacher_logits = all_logits[rows]
        teacher_embeddings = all_embeddings[rows]

        # drop broken teacher outputs: NaN rows, and huge-valued embeddings that are not NaN
        valid_mask = np.isfinite(teacher_logits).all(axis=1)
        valid_mask &= np.isfinite(teacher_embeddings).all(axis=1)
        valid_mask &= np.abs(teacher_embeddings).max(axis=1) < 1e3
        logging.info(f"Dropping {(~valid_mask).sum()} sample(s) with invalid teacher outputs")

        spectrogram_filepaths = np.array(spectrogram_filepaths, dtype=object)[valid_mask]
        audio_filepaths = np.array(audio_filepaths, dtype=object)[valid_mask]
        labels = np.array(labels)[valid_mask]
        teacher_logits = teacher_logits[valid_mask]
        teacher_embeddings = teacher_embeddings[valid_mask]

        # class weights from the samples actually used, rescaled so the mean per-sample weight is 1:
        # the loss keeps its unweighted scale, and dividing by batch size keeps the weighting intact
        weights = 1 / np.sqrt(np.bincount(labels, minlength=config.n_classes))
        weights = weights / weights[labels].mean()

        return (
            spectrogram_filepaths,
            audio_filepaths,
            labels,
            teacher_logits,
            teacher_embeddings,
            weights,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # read sound file as an array of numbers
        audio, sr = sf.read(self.audio[idx])
        audio = audio.astype(np.float32)

        # if the audio is stereo
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # extract the second 3 seconds
        audio = audio[sr * 3 : sr * 6].copy()

        # read spectrogram
        spectrogram = np.load(self.spectrograms[idx])
        spectrogram = from_numpy(spectrogram).clone()

        # read teacher logits
        logits = self.teacher_logits[idx]
        logits = tensor(logits)

        # read teacher embeddings
        embeddings = self.teacher_embeddings[idx]
        embeddings = tensor(embeddings)

        # read label
        label = self.labels[idx]
        label = tensor(label, dtype=long)

        return {
            "audio": (audio, sr),
            "spectrogram": spectrogram,
            "label": label,
            "logits": logits,
            "embeddings" : embeddings
        }

    @staticmethod
    def collate_fn(batch):
        # need a custom collate function because audio needs to be a list if tuples for the birdnet api
        # without this function pytorch's dataloader will instead stack the tensors
        audio = [item["audio"] for item in batch]
        spectrogram = stack([item["spectrogram"] for item in batch])
        label = stack([item["label"] for item in batch])
        logits = stack([item["logits"] for item in batch])
        embeddings = stack([item["embeddings"] for item in batch])

        return {
            "audio": audio,
            "spectrogram": spectrogram,
            "label": label,
            "logits": logits,
            "embeddings": embeddings,
        }
