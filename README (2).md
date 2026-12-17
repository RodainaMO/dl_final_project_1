# Flower Classification: CNNs, Ensembles and a Vision-Language Model

Image classification of **104 flower types** (Petals to the Metal dataset). The project compares a custom CNN trained from scratch, ImageNet-pretrained **VGG16-BN, ResNet50 and GoogLeNet** (frozen backbone, then fine-tuning), and the zero-shot vision-language model **Qwen2.5-VL-3B-Instruct**. It also tests whether **averaging the softmax outputs of the four CNNs** (an ensemble) improves on the best single network.

Full methodology, architectures, experiments, error analysis and limitations are in the technical report: [`report/Flower_Classification_Technical_Report.pdf`](report/Flower_Classification_Technical_Report.pdf).

## Results (untouched test set, 3,712 images)

| Model | Accuracy | Macro-F1 | Inference (ms/image) | Invalid outputs |
|---|---|---|---|---|
| Custom CNN (scratch, augmentation, LR 3e-4) | 72.79% | 65.17% | 6.7 | 0 |
| VGG16-BN (fine-tuned) | 85.61% | 83.39% | 18.5 | 0 |
| ResNet50 (fine-tuned) | 89.47% | 87.93% | 9.1 | 0 |
| GoogLeNet (fine-tuned) | 82.33% | 79.63% | 9.7 | 0 |
| **CNN ensemble (all four)** | **90.38%** | **89.58%** | 44.0 | 0 |
| Qwen2.5-VL-3B (zero-shot, class-constrained prompt) | 51.02% | 45.03% | 2,865.8 | 1.59% (counted as wrong) |

Main findings:

- Transfer learning is the biggest factor: pretrained, fine-tuned CNNs beat the scratch CNN by 9.5 to 16.7 accuracy points. Fine-tuning the last stage adds 14 to 25 macro-F1 points over a frozen backbone.
- Ensembling gives a small but consistent gain over ResNet50 (+0.92 accuracy points, +1.66 macro-F1 points) at about 4.8x the inference time.
- Zero-shot Qwen2.5-VL-3B reaches about 51% accuracy and is roughly 65x slower than the ensemble.
- Results are from a single seed per configuration, with no significance tests (see the report's Limitations section).

## Repository structure

```
.
├── notebooks/
│   ├── 01-data-preparation.ipynb              # download, splits, class mapping, EDA, leakage check, normalization stats
│   ├── 02-custom-cnn.ipynb                    # custom CNN: augmentation, learning rate and dropout experiments
│   ├── 03-pretrained-cnns.ipynb               # VGG16-BN / ResNet50 / GoogLeNet: frozen then fine-tuned
│   ├── 4-qwen-vl-zero-shot.ipynb              # Qwen2.5-VL prompt selection (validation) and test run
│   ├── 05-experiment-comparison.ipynb         # all 19 runs: tables, curves, comparisons (validation only)
│   ├── 06-final-evaluation-on-the-test-set.ipynb  # test metrics, ensemble, confusion matrices, examples
│   └── 07-inference-on-any-image.ipynb        # predict on any image with the ensemble and Qwen
├── utils.py                                   # shared data loading, models, training loop, metrics
├── splits.json                                # fixed train / val / test split
├── class_to_index.json                        # class-to-index mapping used by every model
├── custom_stats.json                          # mean/std for the custom CNN (training split only)
├── logs/                                      # experiments.csv, test_results.csv, test_predictions.csv, ...
├── figs/                                      # generated figures (curves, confusion matrices, examples)
├── report/Flower_Classification_Technical_Report.pdf
├── requirements.txt
└── README.md
```

Run the notebooks in numeric order. Notebook 01 must run first because it creates `splits.json` and `custom_stats.json`, which every other notebook uses.

## Figures

Generated figures live in [`figs/`](figs/) and are the same ones used in the technical report.

![Pipeline](figs/diagram_pipeline.jpg)

![Test results](figs/test_summary.png)

| Figure | File |
|---|---|
| Class distribution / sample images / augmentation preview | `figs/class_distribution.png`, `figs/samples.png`, `figs/augmentation.png` |
| Training and validation curves (19 runs) | `figs/curves_<run name>.png` |
| Augmentation, fine-tuning and all-run comparisons | `figs/cmp_augmentation.png`, `figs/cmp_finetuning.png`, `figs/cmp_all_runs.png` |
| Confusion matrices (custom, vgg, resnet, googlenet, ensemble, qwen_vl) | `figs/cm_<model>.png` |
| Correct / wrong test examples | `figs/correct_<model>.png`, `figs/wrong_<model>.png` |
| Ensemble F1 vs training images | `figs/f1_vs_count.png` |
| Architecture diagrams | `figs/diagram_custom_cnn.jpg`, `figs/diagram_finetuning.jpg`, `figs/diagram_ensemble.jpg` |

![Ensemble confusion matrix](figs/cm_ensemble.png)

## Dataset

- Petals to the Metal flower images: 104 classes, RGB PNG, 192x192 pixels.
- The provided training data are split 80/20 and stratified: **10,202 train / 2,551 validation**. The labelled **test set has 3,712 images** and is used only for final evaluation.
- Download: [Google Drive folder](https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing). The notebooks fetch the archive automatically with `gdown` (file id `1wJuUoXL7dED3iZ17fE16jiYhXnvTTmp1`, about 1.2 GB).
- Leakage check: 3 of the 3,712 test images are byte-identical to a training or validation image. They were kept so the test set is unchanged.

## Models and training

| Model | Weights | Stage 1 | Stage 2 (fine-tuning) |
|---|---|---|---|
| Custom CNN | random init, 4.77 M params | n/a | n/a (30 epochs, from scratch) |
| VGG16-BN | ImageNet | head only, 5 epochs | conv block 5 + head, 8 epochs |
| ResNet50 | ImageNet | head only, 5 epochs | `layer4` + head, 8 epochs |
| GoogLeNet | ImageNet | head only, 5 epochs | `inception5a`, `inception5b` + head, 8 epochs |
| Qwen2.5-VL-3B | `Qwen/Qwen2.5-VL-3B-Instruct` | zero-shot, no training | none |

- Loss: cross-entropy. A checkpoint is saved every epoch; the best one is chosen by **validation macro-F1**.
- Experiments: custom CNN without/with augmentation, learning rate 1e-3 vs 3e-4, dropout 0.3 vs 0.5. Pretrained CNNs: frozen learning rate 1e-3 vs 3e-4; fine-tuning learning rate 1e-4 vs 3e-5 and weight decay 1e-4 vs 1e-2.
- Augmentation (training data only): random resized crop, horizontal flip, rotation up to 20 degrees, colour jitter.
- Qwen2.5-VL: two prompts (basic and class-constrained) were compared on a validation subset (5 images per class); the constrained prompt was chosen before testing. Any answer that is not exactly one of the 104 labels is invalid and counted as incorrect. No adapter weights exist because nothing was trained.

## Reproducibility

- Seeds are fixed with `set_seed()`; the split is saved in `splits.json`; the class order is saved in `class_to_index.json`.
- Every run logs its configuration, per-epoch losses and accuracies, and training time (see `logs/experiments.csv`).
- Install dependencies with `pip install -r requirements.txt` (a GPU is needed for training and for Qwen2.5-VL).
- The notebooks were run on Kaggle/Colab GPUs (Qwen timings on a Tesla T4). The setup cell in each notebook looks for `utils.py` under `/kaggle/input/` or in Google Drive (`/content/drive/MyDrive/flowers_project`); change that path if you run elsewhere.

## Checkpoints

Trained checkpoints are too large for a normal GitHub repository (VGG16-BN alone is several hundred MB). Download them here: **[add link: Release / Google Drive / Hugging Face]**.

Selected checkpoints (best validation macro-F1 per architecture):

- `custom_aug_lr3e-4_do0.3`
- `vgg_ft_lr0.0001_wd0.01`
- `resnet_ft_lr0.0001_wd0.0001`
- `googlenet_ft_lr0.0001_wd0.0001`

The ensemble uses all four. Qwen2.5-VL is loaded directly from Hugging Face using the model id above.

## Quick inference

Open `notebooks/07-inference-on-any-image.ipynb`, point it at any flower image, and it returns the top-5 classes with probabilities from the ensemble (and the Qwen answer for comparison).

## Limitations

- One run per configuration; differences of about one point are suggestive, not proven.
- Small hyperparameter grids; the custom CNN trained for 30 epochs and was still improving.
- Class imbalance (15 to about 625 training images per class), low image resolution and possible label noise.
- Qwen was tested only as the 3B checkpoint, zero-shot, with two prompts.

## License and acknowledgements
 Dataset: Petals to the Metal (Kaggle). Pretrained weights: torchvision ImageNet models and `Qwen/Qwen2.5-VL-3B-Instruct` (Hugging Face), each under its own license.
