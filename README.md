# Knowledge distillation for efficient standard scanplane detection of fetal ultrasound

Code of the paper

> Jacopo Dapueto, Luca Zini, Francesca Odone.
> **Knowledge distillation for efficient standard scanplane detection of fetal ultrasound.**
> *Medical & Biological Engineering & Computing* 62, 73–82 (2024).
> [Paper](https://link.springer.com/article/10.1007/s11517-023-02881-4)

A large teacher (DenseNet169 or SonoNet64) is distilled into a small student (SmallNet or SonoNet)
that recognises the standard planes of fetal ultrasound. Three distillation methods are included:

- **BasicKD**: distillation of the logits;
- **SemCKD**: logits and feature maps, with the layers associated by attention;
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
A GPU with 6 GB of memory is not enough for the hand-crafted distillation from DenseNet169 with batch size 32,
nor for SemCKD from SonoNet64, even with batch size 8.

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

## Pretrained weights

| File | Model | Balanced test accuracy |
|---|---|---|
| [smallnet32_handcrafted.hdf5](weights/smallnet32_handcrafted.hdf5) | SmallNet32 distilled from DenseNet169 with the hand-crafted method | 93.02% |
| [smallnet32.hdf5](weights/smallnet32.hdf5) | SmallNet32 without distillation | 91.27% |
| [sononet32.hdf5](weights/sononet32.hdf5) | SonoNet32 without distillation | 91.75% |
| [teacher_sononet64.hdf5](weights/teacher_sononet64.hdf5) | SonoNet64 (teacher) | 95.02% |
| [teacher_densenet169.hdf5](weights/teacher_densenet169.hdf5) | DenseNet169 (teacher) | 95.55% |

The files are in the folder `weights`. The accuracy is on all the 5271 test images. For example:

```
python scripts/evaluate.py --config configs/student_smallnet32.yaml --weights weights/smallnet32_handcrafted.hdf5 --batch-size 7 --sets test
```

The files of the teachers can be used with `--teacher-weights`. The weights of DenseNet169 probably come from a
different run than the one in the paper.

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

# distillation with BasicKD
python scripts/distill.py --config configs/basic_densenet169_smallnet32.yaml --teacher-weights outputs/teacher_densenet169/weights.hdf5

# distillation with SemCKD
python scripts/distill.py --config configs/semckd_densenet169_smallnet32.yaml --teacher-weights outputs/teacher_densenet169/weights.hdf5

# evaluation of saved weights
python scripts/evaluate.py --config configs/student_smallnet32.yaml --weights outputs/student_smallnet32/weights.hdf5

# heatmaps
python scripts/gradcam.py --config configs/student_smallnet32.yaml --weights outputs/student_smallnet32/weights.hdf5 --class-index 0

# random search of the hyperparameters
python scripts/random_search.py --config configs/handcrafted_densenet169_smallnet32.yaml --trials 20 --teacher-weights outputs/teacher_densenet169/weights.hdf5
```

Every experiment has a file in `configs/` to pass with `--config`. Each script lists its arguments with `--help`. The seed is 42 by default.

For SemCKD use a batch size of at least 32: in our test with 8 the loss became NaN.

The values in `configs/` come from the code used during the work and may not be the final ones of the paper.
The ranges searched in the paper are:

| Hyperparameter | Name in the configs | Range |
|---|---|---|
| λ | `alpha` (only BasicKD) | 0.1, 0.2, ..., 0.9 |
| τ | `temperature` | 1, 2, ..., 10 |
| β | `beta` | 1, 5, 10, 100, 200, 400, 800 |
| weight decay | `wd` | 5e-5, 1e-5, 5e-6, 1e-6, 1e-7, 1e-8 |
| learning rate | `lr` | 0.01, 0.001, 0.0001, 0.00005 |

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

`fetal_kd/distillers/semckd.py` is **not** under the MIT licence: it follows the
[code of the SemCKD authors](https://github.com/DefangChen/SemCKD), which states no licence.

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
