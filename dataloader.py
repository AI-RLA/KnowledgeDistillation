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
        ) = self._index_files()

        self.spectrograms = spectrogram_filepaths
        self.audio = audio_filepaths
        self.labels = labels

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

            # logging.info(f"Found {len(spectrogram_filepaths)} spectrograms for {bird}")
            # logging.info(f"Found {len(audio_filepaths)} spectrograms for {bird}")

        # logging.info(f"Found {len(spectrogram_filepaths)} in total")
        # logging.info(f"Found {len(audio_filepaths)} in total")

        return (
            spectrogram_filepaths,
            audio_filepaths,
            labels,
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

        # read label
        label = self.labels[idx]
        label = tensor(label, dtype=long)

        return {
            "audio": (audio, sr),
            "spectrogram": spectrogram,
            "label": label,
        }

    @staticmethod
    def collate_fn(batch):
        # need a custom collate function because audio needs to be a list if tuples for the birdnet api
        # without this function pytorch's dataloader will instead stack the tensors
        audio = [item["audio"] for item in batch]
        spectrogram = stack([item["spectrogram"] for item in batch])
        label = stack([item["label"] for item in batch])

        return {
            "audio": audio,
            "spectrogram": spectrogram,
            "label": label,
        }
