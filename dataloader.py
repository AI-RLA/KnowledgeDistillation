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
        spectrogram_filepaths = []
        audio_filepaths = []
        labels = []

        # traverse all the birdnames
        for idx, bird in enumerate(config.mapping.keys()):
            logging.info("Processing Bird: " + bird)

            # prepare path to folder containing all the audios
            spectrogram_folder = Path(config.spectrogram_parent_dir + bird)
            audio_folder = Path(config.audio_parent_dir + bird + "/audio/")

            # prepare a list of audio files and append to complete list
            spectrogram_filepaths = spectrogram_filepaths + [
                audio for audio in spectrogram_folder.iterdir()
            ]
            audio_filepaths = audio_filepaths + [audio for audio in audio_folder.iterdir()]
            labels = labels + [idx] * len([audio for audio in audio_folder.iterdir()])

        # determine weights from class sizes
        weights = 1 / np.sqrt( np.bincount(labels) )
        
        logging.info(f"Found {len(spectrogram_filepaths)} spectrograms in total")
        logging.info(f"Found {len(audio_filepaths)} audio files in total")

        logging.info("Read Teacher Logits from Disk")
        teacher_logits = np.load(config.teacher_logits_path)
        logging.info(f"Shape of Logits Matrix: {teacher_logits.shape}")

        logging.info("Read Teacher Embeddings from Disk")
        teacher_embeddings = np.load(config.teacher_embeddings_path).squeeze(1)
        logging.info(f"Shape of Logits Matrix: {teacher_embeddings.shape}")

        if (len(spectrogram_filepaths) == len(audio_filepaths) == teacher_logits.shape[0]):
            logging.info("Number of data samples of spectrograms, audio files and logits are consistent")
        else:
            logging.error("Number of data samples of spectrograms, audio files and logits are not consistent")
            raise Exception("Number of data samples of spectrograms, audio files and logits are not consistent")

        # filter out datasamples where the teacher logits are NaN
        valid_mask = ~np.isnan(teacher_logits).any(axis=1)
        valid_mask = valid_mask & ~np.isnan(teacher_embeddings).any(axis=1)
        logging.error(f"Found {(~valid_mask).sum()} data sample(s) with nan logits")

        # convert to numpy array and filter out the invalid indices
        spectrogram_filepaths = np.array(spectrogram_filepaths, dtype=object)[valid_mask]
        audio_filepaths = np.array(audio_filepaths, dtype=object)[valid_mask]
        labels = np.array(labels)[valid_mask]
        teacher_logits = teacher_logits[valid_mask]
        teacher_embeddings = teacher_embeddings[valid_mask]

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

        # extract the first 3 seconds
        audio = audio[: sr * 3].copy()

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
