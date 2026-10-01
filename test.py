import onnxruntime as ort
import numpy as np
import librosa
from torch.utils.data import DataLoader
from pathlib import Path
from multiprocessing import set_start_method
import logging
import config

# set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# matches ConvertToSpectrogram.py's preprocessing: resample to BirdNET's rate, first 3s segment
SAMPLE_RATE = config.sr
SEGMENT_LENGTH = config.sr * 3

# toggle this to match how the .onnx model below was exported:
# "audio"       -- model has the spectrogram converter baked in, feed it raw waveforms
# "spectrogram" -- model expects a precomputed spectrogram, feed it the .npy files directly
# INPUT_DATATYPE = "spectrogram"
INPUT_DATATYPE = "audio"

MODEL = f"113016_{INPUT_DATATYPE}.onnx"


def load_audio(path):
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(audio) < SEGMENT_LENGTH:
        audio = np.pad(audio, (0, SEGMENT_LENGTH - len(audio)))
    else:
        audio = audio[:SEGMENT_LENGTH]
    return audio.astype(np.float32)


def collate_fn(batch):
    labels = np.array([label for _, _, label in batch])
    if INPUT_DATATYPE == "audio":
        model_input = np.stack([load_audio(audio_path) for audio_path, _, _ in batch])
    else:
        model_input = np.stack([np.load(spec_path) for _, spec_path, _ in batch])
    return {"input": model_input, "label": labels}


if __name__ == "__main__":
    set_start_method("fork")

    logging.info(f"Input type: {INPUT_DATATYPE}")

    logging.info("Loading ONNX Model")
    model_path = f"trained_models/{MODEL}"
    session = ort.InferenceSession(model_path)

    logging.info("Creating Dataset Instance")
    samples = []  # (audio_path, spectrogram_path, label) triples, matched by filename stem

    # traverse all the birdnames
    for idx, bird in enumerate(config.mapping.keys()):
        logging.info("Processing Bird: " + bird)
        bird_dir = Path(config.test_set_dir + bird)
        audio_files = {f.stem: f for f in bird_dir.iterdir() if f.suffix == ".mp3"}
        spec_files = {f.stem: f for f in bird_dir.iterdir() if f.suffix == ".npy"}
        for stem in audio_files.keys() & spec_files.keys():
            samples.append((audio_files[stem], spec_files[stem], idx))

    dataset_len = len(samples)
    logging.info(f"Size of Dataset {dataset_len}")

    loader = DataLoader(
        samples,
        batch_size=1,  # the exported ONNX model was frozen to batch size 1 (no dynamic_axes at export time)
        shuffle=False,
        num_workers=1,
        collate_fn=collate_fn,
    )

    # Get input and output names dynamically (optional but recommended)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name  # probabilities -- ExportModel returns (probabilities, embedding)

    logging.info(f"Input Name: {input_name}")

    all_predictions = []
    all_labels = []

    for idx, batch in enumerate(loader):
        model_input = batch["input"]
        labels = batch["label"]

        # Run the inference
        outputs = session.run([output_name], {input_name: model_input})
        probabilities = outputs[0]

        predictions = probabilities.argmax(axis=-1)
        all_predictions.append(predictions)
        all_labels.append(labels)

    all_predictions = np.concatenate(all_predictions)
    all_labels = np.concatenate(all_labels)

    n_classes = config.n_classes
    class_names = list(config.mapping.keys())

    tp = np.zeros(n_classes)
    fp = np.zeros(n_classes)
    fn = np.zeros(n_classes)

    for c in range(n_classes):
        tp[c] = ((all_predictions == c) & (all_labels == c)).sum()
        fp[c] = ((all_predictions == c) & (all_labels != c)).sum()
        fn[c] = ((all_predictions != c) & (all_labels == c)).sum()

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    for c, name in enumerate(class_names):
        logging.info(f"F1 [{name}]: {f1[c]:.4f}  (precision {precision[c]:.4f}, recall {recall[c]:.4f})")

    logging.info(f"Macro F1: {f1.mean():.4f}")
