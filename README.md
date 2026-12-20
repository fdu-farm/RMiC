<h1 align="center">RMiC</h1>

<p align="center">
  <strong>Ranked Mixture-Based Uncertainty Calibration for Medical Image Regression</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#data-access">Data access</a> ·
  <a href="https://fdu-farm.github.io/RMiC/">Project page</a>
</p>

RMiC calibrates uncertainty without changing point predictions. It uses the spread within each Gaussian component and the disagreement between component means to flag predictions likely to have large errors. The mixture also suggests whether a prediction is too high or too low.

[![RMiC trains a mixture density network, calibrates uncertainty ranking and scale, and estimates error direction in a new domain.](assets/rmic-overview.png)](method_latest2_revised.pdf)

1. **Rank calibration** learns two temperatures and a mixing weight from pairs of samples so that larger errors receive higher uncertainty scores.
2. **Scale calibration** fits a positive slope and an intercept to match predicted variance to observed squared error across bins while preserving the ranking.

## Quick start

This PyTorch release covers **EyeTracking**, which predicts horizontal or vertical gaze position from eye-region fMRI.

### Installation

Use Python 3.10+ and run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

### Download and preprocess

Training requires only **Julian2018**. For cross-domain evaluation, download all four processed [DeepMReye](https://github.com/DeepMReye/DeepMReye) archives.

| Download | OSF folder | HDF5 directory |
| :--- | :--- | :--- |
| [Julian2018 (ZIP)](https://files.de-1.osf.io/v1/resources/mrhk9/providers/osfstorage/62345c6ae9194508ad178e01/?zip=) | `dataset5_free_viewing` | `search/` |
| [Nau2018-Motion (ZIP)](https://files.de-1.osf.io/v1/resources/mrhk9/providers/osfstorage/62345c48ac980a08b79510a5/?zip=) | `dataset2_pursuit` | `pursuit1/` |
| [Polti2022-TTC (ZIP)](https://files.de-1.osf.io/v1/resources/mrhk9/providers/osfstorage/62345c596cd03708af30ef7b/?zip=) | `dataset3_pursuit` | `pursuit2/` |
| [Nau2018-Grid (ZIP)](https://files.de-1.osf.io/v1/resources/mrhk9/providers/osfstorage/62345c611372e808cdcc5c18/?zip=) | `dataset4_pursuit` | `pursuit3/` |

Extract the archives under `data/raw/mreye/`, keeping the original subfolders. If you downloaded only Julian2018, append `--datasets search` to the command below.

```bash
python preprocessing/mreye/preprocess.py --input_dir data/raw/mreye
```

The [converter](preprocessing/mreye/preprocess.py) selects NPZ files according to the [data splits used in our experiments](preprocessing/mreye/splits/) and writes HDF5 files under `data/mreye/`. After adding more archives, rerun the command without `--datasets search` to process the remaining files.

### Training

Train one model per gaze coordinate. Both evaluation notebooks use the horizontal checkpoint by default.

```bash
# Horizontal gaze
python MREye_train_mdn_gating.py --target_axis x --exp 01

# Vertical gaze
python MREye_train_mdn_gating.py --target_axis y --exp 01
```

## Evaluation

Start JupyterLab from the repository root.

```bash
python -m jupyter lab
```

Open either notebook below, set the checkpoint path in the first code cell, and run the cells in order.

```python
CHECKPOINT_PATH = Path("output/search_x_01/best_ckpt.pth")
```

Both notebooks restore the gaze axis and label scaler from the checkpoint. They calibrate on the Julian2018 validation split and freeze the parameters before testing on the three pursuit datasets.

- [**Uncertainty calibration**](MREye_rank_calibration.ipynb) reports MAE, ENCE, and nAUSE per domain. Calibration curves show how closely uncertainty matches error magnitude. Sparsification curves show how error changes as the most uncertain cases are removed.
- [**Error direction**](MREye_bacc.ipynb) measures the weighted offset of the component means from the point prediction. A positive offset suggests underestimation, while a negative offset suggests overestimation. The notebook applies the threshold chosen on the validation set to each test domain and reports balanced accuracy (BAcc). It also compares BAcc across coverage levels, from the strongest directional signals to the full test set.

## Data access

The paper covers four tasks. The commands above use only the EyeTracking data.

| Task | Data sources |
| :--- | :--- |
| EchoEF | [EchoNet-Dynamic](https://echonet.github.io/dynamic/) · [MIMIC-IV-ECHO-Ext (A4C ROI)](https://physionet.org/content/mimic-iv-echo-ext-lvvol-a4c/1.0.0/) |
| SkinLesionPixels | [HAM10000 on Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) |
| BrainAge | [UK Biobank](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/) · [ADNI](https://adni.loni.usc.edu/data-samples/adni-data/) · [SALD](https://fcon_1000.projects.nitrc.org/indi/retro/sald.html) |
| EyeTracking | [DeepMReye on OSF](https://osf.io/mrhk9/) |

EchoNet-Dynamic requires registration. MIMIC-IV-ECHO-Ext, UK Biobank, and ADNI require approved access.

## Citation

The citation will be added when the paper record becomes publicly available.

## Acknowledgements

We thank the teams behind [Well-Calibrated Regression Uncertainty](https://github.com/mlaves/well-calibrated-regression-uncertainty) and [DeepMReye](https://github.com/DeepMReye/DeepMReye) for open-sourcing their code.
