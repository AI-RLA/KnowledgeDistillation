# Knowledge Distillation of BirdNET for Edge Biodiversity Monitoring

This repository distills **BirdNET v3.0** (about 135 million parameters, 11,560 species) into a
**compact convolutional student** of about 98 thousand parameters. The student classifies **nine meadow-
and farmland-bird species** that conservation programmes in Lower Saxony, Germany, prioritize. The
goal is acoustic bird monitoring on low-power edge devices, so that farms can check whether
protected birds are present without manual surveys and without sending audio to the cloud.

It accompanies the paper:

> H. Hameed, F. Sudhoff, J. Schöning, H. Tapken: *Knowledge Distillation and Benchmarking of AI
> Models for Edge Device Biodiversity Monitoring.* In: J. Dörr et al. (eds.), Souveränität in der
> Land-, Forst- und Ernährungswirtschaft, Lecture Notes in Informatics (LNI), Gesellschaft für
> Informatik, Bonn, 2027, pp. 15–21.

## Results at a glance

On a held-out test set of 450 recordings (50 per species), measured on an NVIDIA Jetson AGX Orin
(FP32, ONNX Runtime through Triton):

| | BirdNET v3.0 (teacher) | Student |
|---|---|---|
| Parameters | 135 M | 98,433 (about 1,370× fewer) |
| Model size | 541.6 MB | 1.59 MB |
| Macro F1 (9 species) | 0.80 | 0.71 (89 % of BirdNET) |
| Energy per 3 s segment | 0.735 J | 0.149 J |
| Throughput, end to end | 34.0 segments/s | 120.3 segments/s (3.5×) |
| Throughput, inference only | 49 segments/s | 459 segments/s (9.4×) |

Distillation also speeds up training. The distilled student reaches its best validation macro F1
(0.712) after 29 epochs; training on labels alone needs 77 epochs to reach 0.710. Test accuracy does
not differ significantly between the two (McNemar's test, p = 1.0).

Per-species test F1:

| Species | German name (folder) | BirdNET v3 | Labels only | Distilled |
|---|---|---|---|---|
| Northern Lapwing (*Vanellus vanellus*) | Kiebitz | 0.91 | 0.78 | 0.77 |
| Black-tailed Godwit (*Limosa limosa*) | Uferschnepfe | 0.88 | 0.67 | 0.76 |
| Common Snipe (*Gallinago gallinago*) | Bekassine | 0.80 | 0.70 | 0.70 |
| Eurasian Curlew (*Numenius arquata*) | Grosser_Brachvogel | 0.88 | 0.68 | 0.82 |
| Common Redshank (*Tringa totanus*) | Rotschenkel | 0.86 | 0.73 | 0.78 |
| Eurasian Skylark (*Alauda arvensis*) | Feldlerche | 0.68 | 0.80 | 0.70 |
| Ortolan Bunting (*Emberiza hortulana*) | Ortolan | 0.68 | 0.65 | 0.53 |
| Red Kite (*Milvus milvus*) | Rotmilan | 0.75 | 0.56 | 0.70 |
| Montagu's Harrier (*Circus pygargus*) | Wiesenweihe | 0.73 | 0.46 | 0.58 |
| **Macro F1** | | **0.80** | **0.68** | **0.71** |

## How it works

```
                      ┌──────────────────────────────┐   9 species scores ──► BCE (weight 0.25)
 3 s audio, 32 kHz ──►│ BirdNET v3.0 (teacher)       │
                      └──────────────────────────────┘   1,280-d embedding ──► cosine (weight 0.25)
        │
        ▼  64-band log-mel spectrogram (64 × 251)
 ┌───────────────────────────────────────────────────┐
 │ Student: 4 residual blocks (8 → 16 → 32 → 64 ch), │──► 9 logits ── cross-entropy with label (0.5)
 │ global average pool, dropout 0.2, two linear heads│──► 1,280-d embedding (training only)
 └───────────────────────────────────────────────────┘
```

- **Data:** 15,835 Xeno-canto recordings (232 h, 1,161 recordists, 78 countries), retrieved
  through the Xeno-canto API v3 by scientific name. Each recording is labelled with the species its
  recordist named.
- **Input window:** seconds 3–6 of each recording. This skips the lead-in that often precedes the
  first call; recordings shorter than 6 s are zero-padded. The audio is resampled to mono 32 kHz.
- **Spectrogram:** 64 mel bands, FFT size 512, hop 384, 150–15,000 Hz, in dB relative to the
  maximum, clipped at −80 dB. That gives a 64 × 251 input.
- **Teacher targets:** BirdNET's scores for the nine species and its 1,280-dimensional embedding.
  They're computed once and stored with the recording's name as key. Recordings without a valid
  teacher output are discarded.
- **Split:** a fixed held-out test set of 50 recordings per species, stored separately. The rest is
  split 80/20 into training and validation with a fixed seed.
- **Training:** AdamW (learning rate 1e-3, weight decay 1e-3), cosine annealing with warm restarts
  every 150 epochs, 500 epochs. The training split is oversampled to at least 1,000 samples per
  species per epoch, and SpecAugment-style masking is applied (2 frequency masks of up to 8 bands,
  2 time masks of up to 15 frames). Training runs data-parallel over 32 processes with batch size
  2 each, 64 in total. The checkpoint with the lowest validation loss is kept.

## Repository layout

| Path | Purpose |
|---|---|
| `config.py` | Species list, data paths, hyperparameters and loss weights |
| `teacher.py` | Runs BirdNET v3.0 once over all recordings and stores scores and embeddings in `teacher_outputs.npz` |
| `dataloader.py` | Dataset: matches spectrograms, audio and teacher outputs by file name; drops invalid teacher outputs; oversampling |
| `student.py` | Student network |
| `main.py` | Distributed training (PyTorch DDP), TensorBoard logging, best-checkpoint saving |
| `onnx_export.py` | ONNX export, either with the spectrogram front-end inside the graph (raw-audio input) or the CNN alone (spectrogram input) |
| `test.py` | Per-species and macro F1 of an exported ONNX model on the held-out test set |
| `submitjob.sh` | SLURM job for training |

## Reproducing

### 1. Environment
Python 3.12 or later, with `torch`, `torchaudio`, `numpy`, `librosa`, `soundfile`, `onnx`,
`onnxruntime`, `tensorboard`, `scikit-learn`, `matplotlib`, and the BirdNET Python package
`birdnet`, which downloads the v3.0 acoustic model (ONNX backend) on first use.

### 2. Data
The recordings are not included. They're licensed CC BY-NC-SA or CC BY-NC-ND by their recordists;
download them from [Xeno-canto](https://xeno-canto.org) through its API v3. `config.py` expects this
layout, with the German species names from the table above as folder names:

```
<audio_parent_dir>/<Species>/audio/*.mp3        recordings
<spectrogram_parent_dir>/<Species>/*.npy         64 × 251 spectrograms, same file stems
<test_set_dir>/<Species>/*.mp3, *.npy            held-out test set, 50 recordings per species
<teacher_outputs_path>                           teacher_outputs.npz, written by teacher.py
```

Set the paths in `config.py` to your own locations.

### 3. Teacher outputs
```bash
python teacher.py                        # writes teacher_outputs.npz
```

### 4. Training
```bash
sbatch submitjob.sh                      # torchrun, 32 processes on one node
```
The checkpoint goes to `trained_models/<SLURM_JOB_ID>.pt`, and the TensorBoard logs go to
`training_logs/<SLURM_JOB_ID>/`. For the labels-only baseline, set `ce_loss_weight = 1.0` and the
other two loss weights to 0 in `config.py`.

### 5. Export and evaluation
```bash
python onnx_export.py                    # set model_name and INCLUDE_SPECTROGRAM_CONVERSION in the file
python test.py                           # set MODEL and INPUT_DATATYPE in the file
```

## Acknowledgments

The knowledge-distillation research is part of the *KI-Reallabor Agrar* project, funded by the
Lower Saxony Ministry for Science and Culture (grant No. 11-76251-506/2025). The Edge Device Farm
(*AgrifoodTEF-DE*) is funded by the German Federal Office for Agriculture and Food (grant
No. 28DZI04A23), and the HPC cluster by the BMBF (grant No. 13FH077KI1).

## Citation

```bibtex
@inproceedings{hameed2027kd,
  author    = {Hameed, Hunaid and Sudhoff, Friedrich and Sch{\"o}ning, Julius and Tapken, Heiko},
  title     = {Knowledge Distillation and Benchmarking of {AI} Models for Edge Device Biodiversity Monitoring},
  booktitle = {Souver{\"a}nit{\"a}t in der Land-, Forst- und Ern{\"a}hrungswirtschaft},
  editor    = {D{\"o}rr, J. and others},
  series    = {Lecture Notes in Informatics (LNI)},
  publisher = {Gesellschaft f{\"u}r Informatik},
  address   = {Bonn},
  pages     = {15--21},
  year      = {2027}
}
```

## License

To be decided. The bird recordings used for training are not part of this repository and remain
under their recordists' Creative Commons non-commercial licences.
