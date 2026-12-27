# Knowledge distillation for efficient standard scanplane detection of fetal ultrasound

Code of the paper

> Jacopo Dapueto, Luca Zini, Francesca Odone.
> **Knowledge distillation for efficient standard scanplane detection of fetal ultrasound.**
> *Medical & Biological Engineering & Computing* 62, 73–82 (2024).
> [Paper](https://link.springer.com/article/10.1007/s11517-023-02881-4)

A large teacher (DenseNet169 or SonoNet64) is distilled into a small student (SmallNet or SonoNet)
that recognises the standard planes of fetal ultrasound. Two distillation methods are included:

- **BasicKD**: distillation of the logits;
- **Hand-crafted**, the method of the paper: logits and feature maps, with the first, the central and
  the last layer of the student associated with the corresponding layers of the teacher.

Only the experiments on the public dataset are included. Experiments on private data are not.

## Setup

Python 3.10. The versions in `requirements.txt` are the tested ones.

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux
pip install -r requirements.txt
```

The original experiments used TensorFlow 2.4 and 2.5, so small numerical differences are possible.
TensorFlow 2.10 is the last version that can use the GPU on Windows; it needs
CUDA 11.2 and cuDNN 8.1 (tested with CUDA 11.7 and cuDNN 8.8). The code also runs without a GPU, more slowly.
A GPU with 6 GB of memory is not enough for the hand-crafted distillation from DenseNet169 with
batch size 32.

## Data

The dataset is [FETAL_PLANES_DB](https://doi.org/10.5281/zenodo.3904280) (Burgos-Artizzu et al., 2020).

1. Download `FETAL_PLANES_ZENODO.zip` from Zenodo.
2. Extract it in a folder called `Dataset`, like this:

```
Dataset/
├── FETAL_PLANES_DB_data.csv
└── Images/
    ├── Patient00001_Plane1_1_of_2.png
    └── ...
```

Any other position works with `--dataset-folder`. The images are not part of this repository.
The training and test sets are the official ones. The last 10% of the training rows is the validation set.
The images are kept in memory during the training: about 8 GB of RAM are needed.

## Experiments

All the commands are run from the main folder. The results go to `outputs/<name of the experiment>`:
weights, plots, TensorBoard logs and `results.json`, with the accuracy and the balanced accuracy
(mean of the diagonal of the confusion matrix) of the validation and test sets.

```
# teacher
python scripts/train_teacher.py --config configs/teacher_densenet169.yaml

# student without distillation
python scripts/train_student.py --config configs/student_smallnet32.yaml

# distillation with the method of the paper
python scripts/distill.py --config configs/handcrafted_densenet169_smallnet32.yaml --teacher-weights outputs/teacher_densenet169/weights.hdf5

# evaluation of saved weights
python scripts/evaluate.py --config configs/student_smallnet32.yaml --weights outputs/student_smallnet32/weights.hdf5

# heatmaps
python scripts/gradcam.py --config configs/student_smallnet32.yaml --weights outputs/student_smallnet32/weights.hdf5 --class-index 0

# random search of the hyperparameters
python scripts/random_search.py --config configs/handcrafted_densenet169_smallnet32.yaml --trials 20 --teacher-weights outputs/teacher_densenet169/weights.hdf5
```

Each script lists its arguments with `--help`. The seed is 42 by default.

**The paper gives the ranges of the hyperparameters search, not the selected values, and these are no longer
available. The values in `configs/` come from the code used during the work, so the results can differ from
the paper.** To search again, use `scripts/random_search.py`. The ranges in the paper are:

| Hyperparameter | Name in the configs | Range |
|---|---|---|
| λ | `alpha` (only BasicKD) | 0.1, 0.2, ..., 0.9 |
| τ | `temperature` | 1, 2, ..., 10 |
| β | `beta` | 1, 5, 10, 100, 200, 400, 800 |
| weight decay | `wd` | 5e-5, 1e-5, 5e-6, 1e-6, 1e-7, 1e-8 |
| learning rate | `lr` | 0.01, 0.001, 0.0001, 0.00005 |

The lists under `search` in the configs contain the values found in the code, which are fewer for some
hyperparameters.

### Tables and figures of the paper

In the commands, `D` is `--teacher-weights outputs/teacher_densenet169/weights.hdf5` and
`S` is `--teacher-weights outputs/student_sononet64/weights.hdf5`.

| Paper | Command |
|---|---|
| Table 1 | `python scripts/plot_dataset.py` |
| Table 2, DenseNet169 | `python scripts/train_teacher.py --config configs/teacher_densenet169.yaml` |
| Table 2, MobileNet | `python scripts/train_teacher.py --config configs/teacher_mobilenet100.yaml` (also `075` and `025`) |
| Table 2, SonoNet64 | `python scripts/train_student.py --config configs/student_sononet64.yaml` |
| Table 2, VGG16, Inception-v3, ResNet50/101/152, DenseNet121 | not included |
| Tables 2 and 3, Sec/Frame | not included |
| Table 3 | `python scripts/train_student.py --config configs/student_smallnet32.yaml` (also `smallnet16`, `sononet8`, `sononet16`, `sononet32`) |
| Table 4, BasicKD, SonoNet32 | `python scripts/distill.py --config configs/basic_densenet169_sononet32.yaml D` |
| Table 4, BasicKD, SmallNet32 | `python scripts/distill.py --config configs/basic_densenet169_smallnet32.yaml D`<br>`python scripts/distill.py --config configs/basic_sononet64_smallnet32.yaml S` |
| Table 4, SemCKD | not included, the code of its authors is at https://github.com/DefangChen/SemCKD |
| Table 4, Ours | `python scripts/distill.py --config configs/handcrafted_densenet169_smallnet32.yaml D`<br>`python scripts/distill.py --config configs/handcrafted_sononet64_smallnet32.yaml S` |
| Table 5, 2 associations | `python scripts/distill.py --config configs/handcrafted_densenet169_smallnet32_2associations.yaml D` |
| Table 5, 3 associations | the same as Table 4, Ours, with DenseNet169 |
| Table 5, 4 associations | not included |
| Figures 1 and 2 | illustrations |
| Figure 3 | `python scripts/gradcam.py --config configs/student_smallnet32.yaml --weights <weights>`, before and after the distillation. The script takes the first 6 test images of the class, the paper shows 6 random ones |
| Figure 4 | `confusion-test.png`, saved by all the training scripts and by `evaluate.py`. The logarithmic color scale is not included |

## Differences from the paper

The code was reorganised, but its behaviour was kept also where it differs from the description in the paper.

- **Weights of the losses.** The paper combines the two losses on the output as λ·L_SL + (1−λ)·L_logits.
  BasicKD does the same (`alpha` is λ). The hand-crafted method uses two separate weights,
  `alpha_1` and `alpha_2`, both 1: this is λ = 0.5 with the total multiplied by 2, so `beta` has half of
  the effect of β in the paper.
- **Average of the loss on the feature maps.** The sum of the MSE is divided by *n² + batch size*, where *n*
  is the number of associations.
- **Selection of the weights.** The paper selects the highest validation accuracy. The distillations and
  MobileNet do so. `train_student.py` keeps the lowest validation loss, and `train_teacher.py` with
  DenseNet169 keeps the last epoch (early stopping with patience 5 on the validation loss).
- **Last layer of DenseNet169.** With 3 associations it is the last ReLU of the network, with 2 it is the
  last ReLU inside a convolutional block.
- **Last batch.** The last incomplete batch is dropped, also in validation and test. With batch size 16,
  7 of the 5271 test images are not evaluated. `--batch-size 7` evaluates all the test images.
- **Normalisation.** The training images are divided by their own maximum after the augmentation,
  the validation and test images by 255.
- **Hyperparameters search.** The paper describes a grid search, the search in the code is random. Some values
  listed in the paper are not in the code (weight decay 1e-7 and 1e-8, learning rate 5e-5), and the
  hand-crafted method always uses τ = 4.

## Credits

- Dataset: X. P. Burgos-Artizzu et al., *Evaluation of deep convolutional neural networks for automatic
  classification of common maternal fetal ultrasound planes*, Scientific Reports, 2020.
- SonoNet: C. F. Baumgartner et al., *SonoNet: real-time detection and localisation of fetal standard scan
  planes in freehand ultrasound*, IEEE Transactions on Medical Imaging, 2017.
- BasicKD: G. Hinton et al., *Distilling the knowledge in a neural network*, 2015.
- SemCKD: D. Chen et al., *Cross-layer distillation with semantic calibration*, AAAI, 2021. The projection
  of the feature maps in the hand-crafted method follows its design.
- Grad-CAM: R. R. Selvaraju et al., *Grad-CAM: visual explanations from deep networks via gradient-based
  localization*, ICCV, 2017.

The parts of the code adapted from other projects are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Licence

The code is under the [MIT licence](LICENSE), except the parts adapted from other projects, which keep their
own licences: see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Citation

```bibtex
@article{dapueto2024knowledge,
  title   = {Knowledge distillation for efficient standard scanplane detection of fetal ultrasound},
  author  = {Dapueto, Jacopo and Zini, Luca and Odone, Francesca},
  journal = {Medical \& Biological Engineering \& Computing},
  volume  = {62},
  number  = {1},
  pages   = {73--82},
  year    = {2024},
  doi     = {10.1007/s11517-023-02881-4}
}
```
