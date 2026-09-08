from student import StudentModel
import config

import torch
import torch.nn as nn
import torch.nn.functional as F

import onnx

import numpy as np

export_model = StudentModel(embedding_dim=1280, n_classes=config.n_classes)
weights = torch.load(config.model_file_name, map_location="cpu")
export_model.load_state_dict(weights)
export_model.eval()

example_inputs = torch.randn(1, 64, 376)

onnx_program = torch.onnx.export(export_model, example_inputs, dynamo=True)
onnx_program.save(config.onnx_model_file_name)

# load the model in onnx and check if it is valid
onnx_model = onnx.load(config.onnx_model_file_name)

try:
    onnx.checker.check_model(onnx_model)
except onnx.checker.ValidationError as e:
    print(f"The model is invalid: {e}")
else:
    print("The model is valid.")