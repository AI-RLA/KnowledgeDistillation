# from scripts.student_cnn import StudentModel
from student import StudentModel
import config

import torch
import torch.nn as nn
from torchaudio import transforms as T

import onnx

model_name = "113016"

export_model = StudentModel(embedding_dim=1280, n_classes=config.n_classes)
weights = torch.load("trained_models/" + model_name + ".pt", map_location="cpu")
export_model.load_state_dict(weights)

class ExportModel(nn.Module):
    def __init__(self, spectrogram_pipeline, student_model):
        super().__init__()
        self.spectrogram_pipeline = spectrogram_pipeline
        self.student_model = student_model

    def forward(self, waveform):
        spectrogram = self.spectrogram_pipeline(waveform)
        spectrogram = spectrogram - spectrogram.amax(dim=(-2, -1), keepdim=True)
        logits, embedding = self.student_model(spectrogram)
        probabilities = torch.softmax(logits, dim=-1)
        return probabilities

# spectrogram conversion to make consistent with birdnet -- this part of the pipeline is
# genuinely linear (one tensor in, one tensor out at each step), so Sequential fits it
spectrogram_pipeline = nn.Sequential(
    T.MelSpectrogram(sample_rate=32000, n_fft=512, n_mels=64, f_min=150, f_max=15000, hop_length=int(512 * (1 - 0.25)), center=True, pad_mode="constant", norm="slaney", mel_scale="slaney"),
    T.AmplitudeToDB(stype="power", top_db=80.0),
)

# student_model returns a (logits, embedding) tuple, so softmax can't be chained onto it
# through Sequential -- ExportModel unpacks the tuple and applies softmax to logits only
wrapped_model = ExportModel(spectrogram_pipeline, export_model)

# toggle: True bakes the spectrogram conversion into the graph (model takes raw waveform);
# False exports the CNN alone (model takes a precomputed (64, 251) spectrogram directly)
INCLUDE_SPECTROGRAM_CONVERSION = True

if INCLUDE_SPECTROGRAM_CONVERSION:
    model_to_export = wrapped_model
    example_inputs = torch.randn(1, 96000)  # raw waveform, 3s at 32kHz
    output_suffix = "_audio"
else:
    model_to_export = export_model
    example_inputs = torch.randn(1, 64, 251)  # matches ConvertToSpectrogram.py's actual output shape
    output_suffix = "_spectrogram"

model_to_export.eval()

output_path = "trained_models/" + model_name + output_suffix + ".onnx"

onnx_program = torch.onnx.export(model_to_export, example_inputs, dynamo=True)
onnx_program.save(output_path)

try:
    # load the model in onnx and check if it is valid
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
except onnx.checker.ValidationError as e:
    print(f"The model is invalid: {e}")
else:
    print("The model is valid.")