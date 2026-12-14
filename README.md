# minRF Interpolation

This repository started as a fork of the minimal rectified-flow implementation from [minRF](https://github.com/cloneofsimo/minRF). The fork keeps the original compact training logic and DiT-based flow setup, but shifts the focus toward a different research question:

- data-to-data transport between image classes
- interpolation quality and trajectory structure
- minimal reusable APIs for experiments in notebooks
- evaluation logic that distinguishes real flow behavior from endpoint-only shortcuts

The main extension in this fork is a small research API around the original architecture. It is designed for FashionMNIST source-target transport experiments, especially Sneaker → Ankle Boot.

## What is new in this fork

- a reusable model and dataset setup in [api/flow_model_api.py](api/flow_model_api.py)
- a lightweight training wrapper in [api/training_api.py](api/training_api.py)
- notebook-first evaluation logic for trajectory quality and semantic transitions
- checkpoint save/load helpers for reproducible experiments
- notebook-friendly setup functions for local runs and Colab

## Current research focus

This project is built around a simple but important idea:

- a flow model should not only land near the target distribution
- it should also move along a semantically meaningful trajectory
- for data-to-data interpolation, the path structure matters as much as the endpoint

The current setup is centered on FashionMNIST with a source-target pair such as:

- source: Sneaker (7)
- target: Ankle Boot (9)

The active evaluation notebooks compare:

- identity baseline
- global shift baseline
- linear interpolation oracle
- NN-matched linear interpolation oracle
- learned flow trajectory

They freeze the evaluator and protocol before test evaluation, use a fixed
medium-profile Sneaker → Ankle Boot checkpoint, and report path-based metrics
and qualitative trajectories. Notebook 06 checks sensitivity to additional
seeded test-pair cohorts without tuning the model. Notebook 07 is a draft for
a possible future human review (blinded trajectory sheets and a rating
template); no ratings were collected, so it is not part of the reported results.

This makes the project more suitable for research-oriented notebook analysis and for comparing learned transport against simple geometric baselines.

## Project structure

- [dit.py](dit.py): minimal DiT-style transformer backbone
- [rf.py](rf.py): original rectified-flow training logic
- [api/flow_model_api.py](api/flow_model_api.py): reusable model, dataset, and checkpoint API
- [api/training_api.py](api/training_api.py): training wrapper for the data-to-data flow setup
- [notebooks/02_train_rectified_flow.ipynb](notebooks/02_train_rectified_flow.ipynb): training notebook
- [notebooks/04_evaluation_setup.ipynb](notebooks/04_evaluation_setup.ipynb): frozen evaluator and protocol
- [notebooks/05_main_evaluation.ipynb](notebooks/05_main_evaluation.ipynb): primary RQ2/RQ3 evaluation
- [notebooks/06_robustness_evaluation.ipynb](notebooks/06_robustness_evaluation.ipynb): seeded test-cohort robustness
- [notebooks/07_human_review.ipynb](notebooks/07_human_review.ipynb): draft of a blinded human review (future work, no ratings collected)
- [assets/fmnist_d2d_runs](assets/fmnist_d2d_runs): saved checkpoints for the FashionMNIST flow runs

## Minimal usage

The project is intentionally built to be simple in notebooks:

```python
from api.flow_model_api import prepare_fashionmnist_setup
from api.checkpoint_management import CheckpointManager

setup = prepare_fashionmnist_setup(model_profile='medium', source_class=7, target_class=9)
model = setup['model']
rf_d2d = setup['rf']

manager = CheckpointManager('assets/fmnist_d2d_runs')
payload = manager.load_checkpoint(
    model, 'fmnist_d2d_training', checkpoint_type='best', device=device
)
rf_d2d.model = model
```

## Google Colab paths

Run [notebooks/00_colab_setup.ipynb](notebooks/00_colab_setup.ipynb) first. It
reuses a checkout in the current Colab folder (including a nested
`minRF_interpolation/` directory), otherwise clones into `/content/minRF_interpolation`,
then switches the working directory to the repository root. Notebook 02 saves
checkpoints under that repository's `assets/fmnist_d2d_runs/`, and Notebook 03
uses the same location. It can also find existing checkpoints in the earlier
runtime-level `assets/` directory.

## Training entry point

Training is kept out of the notebook when the workflow is stable. The reusable training wrapper is in [api/training_api.py](api/training_api.py):

```python
from api.training_api import TrainingSpec, train_data_to_data_flow

spec = TrainingSpec(
    model_profile='medium',
    source_class=7,
    target_class=9,
    checkpoint_dir='assets/fmnist_d2d_runs',
    train_epochs=100,
    quick_run=False,
    seed=42,
    deterministic=True,
    checkpoint_every=20,  # or 25
    mixed_precision=True,  # CUDA FP16 with gradient scaling; CPU stays FP32
    load_best_if_available=False,  # train rather than skip when best already exists
)

result = train_data_to_data_flow(spec=spec, device=device)
model = result['model']
rf_d2d = result['rf']
```

This keeps the training loop reproducible and leaves the notebook focused on evaluation, path diagnostics, and interpretation.

The training notebook [notebooks/02_train_rectified_flow.ipynb](notebooks/02_train_rectified_flow.ipynb)
uses this entry point rather than maintaining its own training loop.
`latest` is atomically replaced after every epoch, `best` on validation improvement,
and separate snapshots such as `fmnist_d2d_checkpoint_epoch_0020.pt` are retained
every `checkpoint_every` epochs. Each checkpoint includes model and optimizer
weights, configuration, completed epoch, loss histories, early-stopping state,
and AMP scaler state.

To continue an interrupted run:

```python
spec.resume_from = str(result['latest_path'])  # or a numbered snapshot path
spec.train_epochs = 100  # total target, not 100 additional epochs
result = train_data_to_data_flow(spec=spec, device=device)
```

After a runtime restart, assign `resume_from` directly to the saved path.
Resume takes priority over `load_best_if_available` and cannot be combined with
`force_retrain`. Keep the same class pair, model profile, batch size and precision.
An already early-stopped run requires a larger `patience` to continue.
Legacy checkpoints without resume metadata can still be loaded for evaluation,
but cannot reconstruct a complete interrupted training run.
The seed controls model initialization, data shuffling, random image pairing,
and time sampling. Checkpoints also store these random-generator states, so a
resume reproduces an uninterrupted run on the same software and hardware setup.
Deterministic algorithms can reduce GPU throughput; set `deterministic=False`
only when speed is more important than strict same-environment reproducibility.
Results are not guaranteed to be bitwise identical across different hardware or
PyTorch/CUDA versions.

Each epoch prints training (including data loading), validation and checkpoint
durations separately; these are also returned in `result['epoch_timings']`.
Mixed precision is opt-in in the API and enabled in the notebook for T4 runs.
It does not change the architecture, but can change numerical results.
For Colab, save to persistent storage (for example a mounted Drive directory):
the default `assets/` directory does not survive deletion of the runtime.

## Evaluation workflow

Run notebooks 04, 05 and 06 after selecting the fixed flow checkpoint. Notebook
04 trains or loads a semantic evaluator using only the official training split
and writes a frozen protocol. Notebooks 05 and 06 use the official test split
for paired trajectory evaluation; class means and nearest-neighbor references
are computed from training data. The evaluator's class probabilities are
proxies for semantic progression and alignment, not direct attribute or
distributional-plausibility measurements.

## Colab quick start

Notebook 00 also offers two optional switches: `USE_GOOGLE_DRIVE` keeps
`assets/evaluation/` on Google Drive across runtimes, and `RUN_EVALUATION`
re-runs notebooks 04, 05 and 06 in one go.


Run [notebooks/00_colab_setup.ipynb](notebooks/00_colab_setup.ipynb) first to locate or clone the repository and configure the notebook's working directory and import path. Notebook 02 also performs that bootstrap if it is opened in a fresh runtime.

```python
import sys
from notebooks.utils.colab_paths import find_repository_root

repo_root = find_repository_root()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from api.flow_model_api import prepare_fashionmnist_setup
```

This is usually the cleanest way to keep the repo importable without copying the source files into the notebook itself.

## Notes on the fork

This repository keeps the original minimal-implementation philosophy from the upstream project, but the actual contribution here is not a large framework rewrite. It is a smaller, research-focused extension:

- keep the model compact
- keep training logic readable
- move setup and model logic into reusable API modules
- keep evaluation notebook-driven because the core research question is path quality and semantic transitions

## License

Apache License 2.0, inherited from the upstream project (see [LICENSE](LICENSE)).

## Credits

This project is a fork of the minimal rectified-flow work by Simo Ryu. The core architecture and initial ideas remain from that codebase, while the data-to-data adaptation, evaluation framing, and API cleanup are the project-specific additions in this fork.

## Citation

If you use this repo in its forked or adapted form, please cite the upstream project and also refer to this fork as a custom research extension.

```bibtex
@misc{ryu2024minrf,
  author       = {Simo Ryu},
  title        = {minRF: Minimal Implementation of Scalable Rectified Flow Transformers},
  year         = 2024,
  publisher    = {GitHub},
  url          = {https://github.com/cloneofsimo/minRF}
}
```
