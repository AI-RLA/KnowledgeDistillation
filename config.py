import os

# bird species relevant to us
mapping = {
    "Kiebitz" : "Vanellus vanellus_Northern Lapwing", # 6365
    "Uferschnepfe" : "Limosa limosa_Black-tailed Godwit", # 3236
    "Bekassine" : "Gallinago gallinago_Common Snipe", # 2410
    "Grosser_Brachvogel" : "Numenius arquata_Eurasian Curlew", # 3956
    "Rotschenkel" : "Tringa totanus_Common Redshank", # 6163
    "Feldlerche" : "Alauda arvensis_Eurasian Skylark", # 145
    "Ortolan" : "Emberiza hortulana_Ortolan Bunting", # 2104
    "Rotmilan": "Milvus milvus_Red Kite",  # 3586
    "Wiesenweihe": "Circus pygargus_Montagu's Harrier",  # 1375
}

n_classes = len(mapping)

spectrogram_parent_dir = "/home/huhameed/datasets/birddata/Spectrograms/"
audio_parent_dir = "/home/huhameed/datasets/birddata/"
test_set_dir = "/home/huhameed/datasets/birddata/test_set/"

# serial number of the bird name in the logits array
logit_indices = [
    6364,
    3235,
    2409,
    3955,
    6162,
    144,
    2103,
    3585,
    1374,
]

embedding_dim = 1280

# birdnet weights path
birdnet_weights = "/home/huhameed/birdnet/BirdNet_v2.4/audio-model.tflite"

learning_rate = 1e-3
batch_size = 2
n_epochs = 500

# path to numpy matrices with logits
teacher_outputs_path = "/home/huhameed/datasets/birddata/teacher_outputs.npz"

# determine number of workers from the slurm arg
n_workers = 4

# trian test val split fractions
train, val, test = 0.8, 0.2, 0.
assert (train + val + test == 1.)

# random seed
random_seed = 19

# file for the model saved
model_file_name = "trained_models/" + os.environ.get("SLURM_JOB_ID", "local") + ".pt"
onnx_model_file_name = "trained_models/" + os.environ.get("SLURM_JOB_ID", "local") + ".onnx"

# log dir for tensorboard logs
log_dir = os.path.join("training_logs", os.environ.get("SLURM_JOB_ID", "local"))

weight_decay = 1e-3

embedding_loss_weight = 0.33
bce_loss_weight = 0.33
ce_loss_weight = 0.34
assert (embedding_loss_weight + bce_loss_weight + ce_loss_weight) == 1.0

dropout = 0.2

# sampling rate
sr = 32000