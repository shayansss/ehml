# EHML: Extended Hybrid Machine Learning

This repository accompanies our 2024 paper [Bridging Diverse Physics and Scales of Knee Cartilage With Efficient and Augmented Graph Learning](https://doi.org/10.1109/ACCESS.2024.3416872).

EHML combines a low-fidelity (LF) finite element simulation with a graph neural network to predict high-fidelity (HF) cartilage responses. We trained the network on paired tissue-scale simulations and evaluated it on a knee model without retraining. Data augmentation improved prediction accuracy in most of the knee-scale comparisons.

![EHML trains a graph neural network on paired tissue simulations and predicts knee cartilage responses without retraining](assets/workflow.png)

## Citation

If you use this code in your research, please cite our [paper](https://shayansss.github.io/files/2024_06_b.pdf).

```bibtex
@ARTICLE{Sajjadinia2024c,
  author={Sajjadinia, Seyed Shayan and Carpentieri, Bruno and Holzapfel, Gerhard A.},
  journal={IEEE Access},
  title={Bridging Diverse Physics and Scales of Knee Cartilage With Efficient and Augmented Graph Learning},
  year={2024},
  volume={12},
  pages={86302--86318},
  doi={10.1109/ACCESS.2024.3416872}
}
```

## Hardware and Software Requirements

- We used a CPU for preprocessing and a GPU for training. Both stages can run on a CPU.
- For finite element analysis (FEA), we used Abaqus 2021 with Visual Studio 2019 and Intel® Parallel Studio XE 2020 to compile the Fortran subroutines.
- Use Python 3.10 and the packages in [environment.yml](ai/environment.yml) for machine learning. Run the FEA scripts separately in Abaqus/CAE 2021's Python 2.7 environment.

## Installation

From the repository root, create and activate the Conda environment and check the available commands.

```powershell
conda env create -f ai/environment.yml
conda activate py10
python main.py --help
```

For FEA, keep all three [archive parts](fea/models/) together and extract `database.zip` with a tool that supports split ZIP archives. Place the extracted `fea.cae`, [simulation.py](fea/simulation.py), [visualization.py](fea/visualization.py) and [subroutines.for](fea/subroutines.for) in `C:\Temp\DA`. The Abaqus interpreter needs NumPy, SciPy and Matplotlib.

## Dataset Generation

Set the Abaqus/CAE working directory to `C:\Temp\DA`. In [simulation.py](fea/simulation.py), set `MODEL = "tissue"` for 50 tissue cases or `MODEL = "knee"` for six knee cases. Use **File > Run Script** to run the script once for each model. Each run replaces the selected model's output directory.

Copy `C:\Temp\DA\gnn_datasets` to the repository root, preserving the `Simple_3D` and `knee` subdirectories, metadata and runtime CSVs. From the repository root, convert both datasets to TFRecords.

```powershell
python main.py convert
```

To convert one dataset at a time, use `python main.py convert Simple_3D` or `python main.py convert knee`. Only the tissue dataset is required for transformation fitting and training.

## Experiment Workflow and Expected Results

Run [main.py](main.py) from the repository root. Fit the transformations once before training any of the 16 experiments.

```powershell
python main.py transform
python main.py train 1
```

`transform` uses the tissue training split to compare four preprocessing options. It saves `transformation.pdf`, `with_norm_stats.pkl`, `with_yeo_stats.pkl`, `with_cbrt_stats.pkl` and `Simple_3D_transform_stats.pkl`. Keep `Simple_3D_transform_stats.pkl` in the repository root for training and evaluation.

`train` takes one experiment ID from 1 to 16. For each of six training methods, it pretrains an autoencoder and trains two graph predictors, one with the encoder and one without it. Weights and training histories go in `res/`.

To train all 16 experiments, use this PowerShell loop in place of `python main.py train 1`.

```powershell
foreach ($id in 1..16) {
    python main.py train $id
    if ($LASTEXITCODE -ne 0) { break }
}
```

| Command | Inputs | Outputs |
| --- | --- | --- |
| `python main.py validation` | Training histories for experiments 1–8 | `combined.pdf` and `gnn.pdf` |
| `python main.py evaluate` | Both datasets, fitted statistics and checkpoints for experiments 1–16 | Printed knee and tissue MSE tables, `3d_boxplot.pdf` and `C:\Temp\DA\results.pkl` |
| `python main.py runtimes` | `time_hf.csv` and `time_lf.csv` from both datasets | Printed per-case times in minutes and seconds, plus means and standard deviations in minutes |

`validation` and `runtimes` do not need TensorFlow.

For the pointwise error maps, run [visualization.py](fea/visualization.py) in Abaqus/CAE with `results.pkl` and the `knee.odb` from the LF knee simulation in `C:\Temp\DA`. The script adds pointwise mean squared error (PMSE) fields to the ODB and saves `3d_inductive.pdf`. Use `python main.py evaluate --abaqus-dir PATH` to export `results.pkl` elsewhere for transfer to the Abaqus machine.

## Experiment Customization

Edit [experiment.json](ai/experiment.json) to adjust the compression ratio, frame length, number of message passing steps, rotation and spatial perturbation. [The training code](ai/ehml.py) enables random temporal interpolation only for experiments 1–8. Knee evaluation pairs experiment `i` with `i + 8`. Keep the compression ratio, frame length and number of message passing steps the same within each pair.

For an introduction to surrogate modeling, see our [PMSE project](https://github.com/shayansss/pmse).

## FAQ

**What distinguishes EHML from the original HML approach?**

EHML extends our [original HML framework](https://github.com/shayansss/hml) through physics-constrained data augmentation, feature transformations, cost-sensitive learning and subgraph resampling, with a particular emphasis on generalization across geometrical scales.

**Can the published results be reproduced exactly?**

We expect similar trends under comparable conditions, but random initialization and sampling can affect individual values. To limit computational costs during peer review, we reran only the experiments relevant to each comment, so some figures and tables may reflect different runs.

**Are there any corrections or clarifications to the paper?**

We acknowledge a few typographical oversights. The [material subroutine](fea/subroutines.for) computes fibril stretch as $\lVert\mathbf{F}\mathbf{N}^I\rVert$. For the paper’s stretch expression to give the same result, read $\mathbf{n}^I$ there as the rotated reference direction $\mathbf{R}\mathbf{N}^I$. In the fibril direction expression, it denotes the current direction. The LF model uses the software’s logarithmic strain $\ln\mathbf{V}$ and standard viscoelastic formulation. The indenter’s lateral displacement components were sampled independently from $U(-0.5, 0.5)$ mm. The paper omitted the minus sign from the lower bound and described the cube-root transformation as cubic.

**How did you handle simulations with irregular time increments?**

We resampled the synchronized HF and LF results at 10 equally spaced times per simulation, including both endpoints, before applying temporal augmentation.

**How does EHML compare with physics-informed neural networks?**

We did not perform a direct comparison. EHML incorporates physical information through a low-fidelity numerical simulation, whereas physics-informed neural networks commonly incorporate governing equations into the learning process. Both approaches have advantages and limitations and could potentially be combined.

## Last update

This is the final public release of the research code accompanying our paper. We substantially improved code formatting, organization and documentation for clarity and ease of use. No further updates or maintenance are planned.