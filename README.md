# 3D U-Net fault segmentation, tested on the F3 block

A PyTorch re-implementation of the FaultSeg3D idea (Wu et al., 2019): a small 3D U-Net
trained on synthetic faulted seismic cubes, then applied to real data. It adds a wider
synthetic generator, Kaggle training notebooks, fine-tuning on real fault labels, and a
real-data score on the Netherlands F3 block.

Status: research prototype. The output is a fault-likelihood volume that an interpreter
can use as a first-pass attribute. It is not accurate enough for unreviewed fault picking.

## Results

**Synthetic test** (FaultSeg validation cubes 0-5, voxel F1 at probability 0.5):

| Model | F1 |
|---|---|
| `weights/synthetic_v1_11h.pt` (11 GPU h, first generator) | 0.885 |
| `weights/synthetic_wide_v2.pt` (+7 GPU h, wider generator) | 0.880 |
| FaultSeg `fseg-70` weights | 0.784 (0.829 at 0.9) |

**Real data** (F3, 64 held-out sections with CRACKS labels, F1 with 3-pixel tolerance at 0.5):

| Model | F1 | Expert faults found |
|---|---|---|
| `synthetic_v1_11h.pt` | 0.05 | 2% |
| `synthetic_wide_v2.pt` | 0.06 | 3% |
| FaultSeg `fseg-70` | 0.16 | 47% |
| `v1_finetuned_cracks.pt` (v1 + 1200 fine-tune steps on CRACKS) | 0.27 | 66% |

The CRACKS annotators agree with each other only to about 0.6 on this measure, so 0.6 is
closer to the ceiling than 1.0.

**By eye on F3**, `synthetic_wide_v2.pt` gives the cleanest result: the main fault on
inline 280 is nearly continuous, picks are thin, flat layers stay empty, and there is no
false line at the dead-trace edge. Its label score does not reflect this, so both the
score and the sections should be looked at.

![F3 inline 280](figures/f3_models_il280.png)
![F3 time slice 1700 ms](figures/f3_models_t1700.png)

Panels: seismic, v1 model, wide v2 model, CRACKS fine-tuned model. More views are in
`figures/`, including a comparison with the FaultSeg weights (`cmp_f3_il280.png`) and
sample cubes from both generators (`synth_preview.png`, `synth2_preview.png`).

## Layout

| Path | What it is |
|---|---|
| `fseg/model.py` | 3D U-Net (3 pooling levels, 16-32-64-128 features, about 1.46 M parameters) |
| `fseg/synth.py` | first synthetic generator |
| `fseg/synth2.py` | wider generator: large-throw, curved and parallel/conjugate faults, faults dying out upward, unconformities, chaotic intervals, varying wavelets, gain stripes, dead traces |
| `train.py` | CPU/GPU training on synthetic cubes |
| `kaggle/*.ipynb` | self-contained Kaggle GPU notebooks (v1: from scratch; v2: continue on the wider generator) |
| `build_kaggle_nb*.py` | scripts that generate the notebooks from the code above |
| `finetune.py` | fine-tune on CRACKS labels mixed with synthetic cubes |
| `predict.py` | overlapping-patch prediction on a full volume |
| `load_f3.py`, `plot_f3.py` | read the F3 SEG-Y into a cube and plot sections |
| `tools/` | CRACKS volume builder, scoring, FaultSeg weight conversion, comparison plots |
| `weights/` | three trained models |

## Use

```
pip install -r requirements.txt

# F3: SEG-Y -> cube -> fault likelihood -> plots
python load_f3.py path/to/Seismic_data.sgy out/f3.npy
python predict.py out/f3.npy out/f3_fault.npy --ckpt weights/synthetic_wide_v2.pt
```

Input is z-scored amplitude in (inline, crossline, time) order. Output is uint8 fault
probability (0-255). Prediction on the full F3 volume takes about 15 minutes on a
10-core laptop CPU.

## Data (not included)

Scripts expect these under the project folder; nothing here is redistributed.

- **FaultSeg** cubes and weights: clone https://github.com/xinwucwp/faultSeg into `tp/fs/`.
  Used for validation and as 15-25% of training cubes.
- **F3 block** seismic (Netherlands offshore, dGB Open Seismic Repository).
- **CRACKS** fault labels on F3 (Zenodo record 13926822): `images.zip` and
  `fault_segmentations.zip` into `dl/cracks/`, then `python tools/build_cracks.py`.

## Licences and credit

- **Trained weights in `weights/`: non-commercial research use only.** All three were
  trained partly on the FaultSeg synthetic cubes, which are released under CC BY-NC.
  A model for commercial use would need retraining with `WU_MIX = 0`.
- CRACKS labels: CC BY 4.0. Check the F3 dataset's own terms before redistributing data.
- Code licence: not chosen yet (add a LICENSE file before making the repository public).

References:

- Wu, X., Liang, L., Shi, Y., Fomel, S. (2019). FaultSeg3D: using synthetic data sets to
  train an end-to-end convolutional neural network for 3D seismic fault segmentation.
  Geophysics 84(3).
- Prabhushankar, M. et al. (2024). CRACKS: crowdsourcing resources for analysis and
  categorization of key subsurface faults.
