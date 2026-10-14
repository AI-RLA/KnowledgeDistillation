"""Export a trained student to ONNX for the Edge-Farm benchmark (Triton on the Jetsons).

Three variants:

    --frontend ingraph --stft conv   waveform (B, 96000) @ 32 kHz -> front-end -> trunk -> softmax (B, 9)
                                     [the default; "v4c"]
    --frontend ingraph --stft op     the same, with the ONNX STFT op instead of a Conv1d
    --frontend none                  spectrogram (B, 64, 251) -> trunk -> softmax (B, 9);
                                     the client computes the front-end

    python onnx_export.py --checkpoint trained_models/<job>.pt --out trained_models/<job>.onnx

Measured on edge-03 (Jetson AGX Orin, 447 files), end-to-end segments/s in device mode:
conv 123.6, op 85.5, none 82.2 -- the ONNX STFT op has no fast GPU path there, and without
an in-graph front-end the Jetson's CPU has to compute it. Hence conv is the default.

After a passing self-check the model is stamped with its provenance (ONNX metadata_props,
``kd.*``): the recipe, the class order, the checkpoint's sha256 and the self-check result.
KD-Benchmark-Birdnet's bench/add_student.py refuses a model without it -- the retrofitted
studentv4.onnx had no such record, which is how a wrong front-end got benchmarked.

The student is trained on precomputed spectrograms (dataloader.py loads .npy files), so
the in-graph front-end has to reproduce the script that made them, ConvertToSpectrogram.py,
exactly:

    librosa.load(sr=32000) -> 3 s segment -> peak-normalise -> librosa.feature.melspectrogram
    (n_fft 512, hop 384, 64 Slaney mels, 150-15000 Hz, centred, zero padding, power 2)
    -> librosa.power_to_db(ref=np.max, top_db=80)

Why not torchaudio's MelSpectrogram + AmplitudeToDB: studentv4.onnx was built that way and
it silently changed the model's input -- HTK mel scale without area normalisation, reflect
padding, and dB at a fixed ref=1.0 with no floor. The same weights scored 0.602 top-1 on
the 447-file paper test set through that front-end and 0.881 through this one.
AmplitudeToDB cannot express a per-segment max reference at all, and on (batch, freq, time)
input its top_db clamp takes the max over the whole batch. So the filterbank comes from
librosa itself and the dB step is written out.

--stft conv exists because the ONNX STFT op may have no GPU kernel in ONNX Runtime's CUDA
provider; as a Conv1d the whole front-end is Conv/MatMul, which does.
"""

import argparse
import datetime
import hashlib
import json
import math

import librosa
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from student import StudentModel

# ConvertToSpectrogram.py's parameters -- the spectrograms under
# config.spectrogram_parent_dir were made with these. Change them together or not at all.
SEGMENT_SECONDS = 3.0
N_FFT = 512
HOP_LENGTH = 384
N_MELS = 64
FMIN = 150
FMAX = 15_000
TOP_DB = 80.0
AMIN = 1e-10  # librosa.power_to_db's default

SEGMENT_SAMPLES = int(config.sr * SEGMENT_SECONDS)  # 96000
FRAMES = 1 + SEGMENT_SAMPLES // HOP_LENGTH  # 251, librosa's centred frame count

# Triton 24.07 on the Jetsons ships ONNX Runtime 1.18, which reads IR <= 10. The
# exporter writes a newer IR by default; studentv4.onnx was IR 10 / opset 20.
OPSET = 20
IR_VERSION = 10


class TrainingFrontend(nn.Module):
    """Raw 32 kHz segments (B, 96000) -> the dB mel spectrogram (B, 64, 251) training saw."""

    def __init__(self, stft: str = "op"):
        super().__init__()
        self.stft = stft
        # Periodic Hann, as scipy.signal.get_window("hann", fftbins=True) in librosa.
        window = torch.hann_window(N_FFT, periodic=True, dtype=torch.float64)
        mel_basis = librosa.filters.mel(
            sr=config.sr, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX
        )  # (64, 257): Slaney scale, Slaney area normalisation
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        if stft == "op":
            self.register_buffer("window", window.float())
        else:
            # rfft of the windowed frame as two convolutions: bin k is
            # sum_n w[n] x[n] e^{-2 pi i k n / N}.
            n = torch.arange(N_FFT, dtype=torch.float64)
            k = torch.arange(N_FFT // 2 + 1, dtype=torch.float64)
            angle = 2 * math.pi * k[:, None] * n[None, :] / N_FFT
            self.register_buffer("dft_real", (torch.cos(angle) * window).float().unsqueeze(1))
            self.register_buffer("dft_imag", (-torch.sin(angle) * window).float().unsqueeze(1))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # Peak-normalise each segment. The dB step below is relative to each segment's max,
        # so gain cancels there -- but AMIN clamps *absolute* power first, and without this
        # a quiet recording loses everything below 1e-10 (measured: up to 17 dB off).
        peak = waveform.abs().amax(dim=-1, keepdim=True)
        waveform = waveform / torch.where(peak > 0, peak, torch.ones_like(peak))

        if self.stft == "op":
            spec = torch.stft(
                waveform,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                window=self.window,
                center=True,
                pad_mode="constant",
                return_complex=True,
            )
            power = spec.abs().pow(2)
        else:
            frames = F.pad(waveform, (N_FFT // 2, N_FFT // 2)).unsqueeze(1)
            real = F.conv1d(frames, self.dft_real, stride=HOP_LENGTH)
            imag = F.conv1d(frames, self.dft_imag, stride=HOP_LENGTH)
            power = real * real + imag * imag  # (B, 257, T)

        mel = torch.matmul(self.mel_basis, power)  # (B, 64, T)
        db = 10.0 * torch.log10(torch.clamp(mel, min=AMIN))
        db = db - db.amax(dim=(-2, -1), keepdim=True)  # ref=np.max, per segment
        return torch.clamp(db, min=-TOP_DB)


class ExportModel(nn.Module):
    """Optional front-end, the student, and a softmax over the classifier head only.

    The embedding head was a distillation target; nothing downstream reads it, so it is
    left out of the graph (as in studentv4.onnx).
    """

    def __init__(self, student: StudentModel, frontend: TrainingFrontend | None):
        super().__init__()
        self.frontend = frontend
        self.student = student

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frontend is not None:
            x = self.frontend(x)
        logits, _ = self.student(x)
        return torch.softmax(logits, dim=-1)


def librosa_spectrogram(segment: np.ndarray) -> np.ndarray:
    """ConvertToSpectrogram.py steps 3-4 for one 32 kHz segment -- the reference."""
    peak = np.max(np.abs(segment))
    segment = segment / peak if peak > 0 else segment
    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=config.sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
    )
    return librosa.power_to_db(mel, ref=np.max, top_db=TOP_DB)


def test_signal(rows: int) -> np.ndarray:
    """Chirps over noise at falling levels, plus a silent last row for the peak guard."""
    rng = np.random.default_rng(0)
    t = np.arange(SEGMENT_SAMPLES) / config.sr
    out = np.zeros((rows, SEGMENT_SAMPLES), dtype=np.float32)
    for row in range(rows - 1):
        chirp = np.sin(2 * np.pi * (500 + 2000 * row) * t * (1 + t))
        noise = 0.05 * rng.standard_normal(SEGMENT_SAMPLES)
        out[row] = (10.0 ** -(row + 1)) * (chirp + noise)
    return out


def self_check(model: ExportModel, path: str, input_name: str) -> None:
    onnx.checker.check_model(onnx.load(path), full_check=True)

    waveform = test_signal(4)
    with torch.no_grad():
        if model.frontend is not None:
            x = torch.from_numpy(waveform)
            # The in-graph transform against the one the training data was made with.
            reference = np.stack([librosa_spectrogram(row) for row in waveform])
            d_db = float(np.abs(model.frontend(x).numpy() - reference).max())
            print(f"front-end vs ConvertToSpectrogram.py: max|d| = {d_db:.2e} dB")
            assert d_db <= 0.05, d_db
        else:
            d_db = None
            x = torch.from_numpy(np.stack([librosa_spectrogram(row) for row in waveform]))
        expected = model(x).numpy()

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    actual = session.run(None, {input_name: x.numpy()})[0]
    d = float(np.abs(actual - expected).max())
    print(f"ONNX Runtime vs PyTorch: max|d| = {d:.2e}")
    assert d <= 1e-4, d
    print("The model is valid.")
    return {"frontend_vs_librosa_db": d_db, "ort_vs_torch": d}


def recipe() -> dict:
    """The transform the model expects, as bench/add_student.py compares it."""
    return {
        "sample_rate": config.sr,
        "segment_seconds": SEGMENT_SECONDS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "fmin": FMIN,
        "fmax": FMAX,
        "top_db": TOP_DB,
        "amin": AMIN,
        "mel": "slaney",
        "db_ref": "max",
        "pad_mode": "constant",
        "peak_normalize": True,
    }


def stamp(path: str, args: argparse.Namespace, check: dict) -> None:
    """Write provenance into metadata_props. Metadata does not change what the model computes."""
    with open(args.checkpoint, "rb") as handle:
        checkpoint_sha256 = hashlib.sha256(handle.read()).hexdigest()
    props = {
        "kd.exporter": "knowledgedistillation-separateproc/onnx_export.py",
        "kd.frontend": args.frontend,
        "kd.stft": args.stft if args.frontend == "ingraph" else "none",
        "kd.recipe": json.dumps(recipe(), sort_keys=True),
        "kd.labels": json.dumps(list(config.mapping)),
        "kd.checkpoint_sha256": checkpoint_sha256,
        "kd.self_check": json.dumps(check, sort_keys=True),
        "kd.exported_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    model = onnx.load(path)
    del model.metadata_props[:]
    for key, value in props.items():
        model.metadata_props.add(key=key, value=value)
    onnx.save(model, path)
    print(f"Stamped provenance: {', '.join(props)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", default=config.model_file_name)
    parser.add_argument("--out", default=config.onnx_model_file_name)
    parser.add_argument("--frontend", choices=["ingraph", "none"], default="ingraph")
    parser.add_argument("--stft", choices=["op", "conv"], default="conv")
    args = parser.parse_args()

    student = StudentModel(embedding_dim=config.embedding_dim, n_classes=config.n_classes)
    student.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    frontend = TrainingFrontend(args.stft) if args.frontend == "ingraph" else None
    model = ExportModel(student, frontend).eval()

    if frontend is not None:
        input_name, example = "waveform", torch.from_numpy(test_signal(2))
    else:
        input_name, example = "spectrogram", torch.randn(2, N_MELS, FRAMES)
    batch = torch.export.Dim("batch", min=1, max=1024)

    onnx_program = torch.onnx.export(
        model,
        (example,),
        input_names=[input_name],
        output_names=["softmax"],
        dynamic_shapes=({0: batch},),
        opset_version=OPSET,
        dynamo=True,
    )
    onnx_program.save(args.out)

    onnx_model = onnx.load(args.out)
    if onnx_model.ir_version > IR_VERSION:
        onnx_model.ir_version = IR_VERSION
        onnx.save(onnx_model, args.out)

    print(
        f"Exported {args.out}: {input_name} -> softmax, frontend={args.frontend}, stft={args.stft}"
    )
    stamp(args.out, args, self_check(model, args.out, input_name))


if __name__ == "__main__":
    main()
