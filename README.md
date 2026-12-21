# JEPA Dots • Unofficial PyTorch Reproduction
turn on the stove and put the moka pot on it:

<img src="./assets/libero_10.gif" alt="데모" width="400" />

pick up the ketchup and place it in the basket:

<img src="./assets/libero_object.gif" alt="데모" width="400" />

pick up the black bowl on the cookie box and place it on the plate: 
<img src="./assets/libero_spatial.gif" alt="데모" width="400" />



[Original paper](https://arxiv.org/abs/2611.24062) · [Results](#results) · [Quick start](#quick-start) · [Reproduction notes](#reproduction-notes) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

This independent implementation of **JEPA Dots** trains a language-guided robot policy and a visual world model together. On a single RTX 4090, the policy completed **3,008 of 4,000 LIBERO episodes (75.2%)** across 40 tasks. Training took about **30 minutes** and closed-loop evaluation took **1 hour 58 minutes**.

The central question is whether a robot can change its plan when an instruction changes while still predicting the same physical outcome for a fixed action. JEPA Dots separates these two computations. The policy sees the instruction, while the world model predicts future visual features from observations and supplied actions.

## Parameters
|  | Parameters   |
|------------|--------:|
| Total      | ~39.26M |
| Trainable  | ~16.55M |
## Results

Each suite contains 10 tasks. We evaluated one checkpoint on 50 official initial states per task with two random streams. All 40 tasks appeared in training. These scores measure closed-loop control on familiar tasks and do not establish generalization to unseen tasks.

| LIBERO suite | Successful episodes | This implementation | Paper, Run A | Paper, 3-run mean |
|:--|--:|--:|--:|--:|
| Spatial | 824 / 1,000 | 82.4% | 90.4% | 88.3% |
| Object | 886 / 1,000 | 88.6% | 95.8% | 94.1% |
| Goal | 821 / 1,000 | 82.1% | 88.5% | 86.8% |
| LIBERO-10 | 477 / 1,000 | 47.7% | 64.8% | 58.4% |
| **Overall** | **3,008 / 4,000** | **75.2%** | **84.9%** | **81.9%** |

The overall score was **6.7 percentage points below the paper’s three-run mean**. LIBERO-10 showed the largest gap at 10.7 points. The comparison uses [Tables 3 and 4 of the paper](https://www.alphaxiv.org/pdf/2611.24062?page=7). With one training run, we cannot separate implementation differences from variation across random seeds.

[Per-task results](results/task-results.csv) · [Evaluation summary](results/summary.json)

## Quick start

Run the commands below from the repository root. The Python entry points handle paths and LIBERO setup automatically.

### Install

Use Linux with an NVIDIA GPU, a compatible driver and EGL for headless MuJoCo. Training requires BF16 support. Allow about 34 GB for demonstrations plus space for dependencies, simulator assets and checkpoints. We recommend 64 GB of system RAM for the in-memory image cache.

```bash
conda create -n jepadots python=3.12 -y
conda activate jepadots
python -m pip install -r requirements.txt
```

If CUDA is unavailable, check your driver and install a matching [PyTorch and torchvision build](https://pytorch.org/get-started/locally/). The first run needs network access for the [LIBERO simulator](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01), [demonstrations](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Only video rendering requires FFmpeg with libx264.

### Train, evaluate and render

```bash
python download_data.py   # Fetch 40 tasks and test the simulator
python train.py           # Train for 60 epochs by default
python evaluate.py        # Evaluate best.pt over 4,000 episodes
python render.py          # Save four successful replays
```

**Already have a checkpoint?** Put the matching `best.pt` in `checkpoints/` and start with `python evaluate.py`. Evaluation uses the stored instruction embeddings and skips downloading demonstrations. Run `python render.py` after evaluation with the same checkpoint. The renderer retries previously successful initial states and saves a video only when LIBERO confirms success again.

### Settings and outputs

Edit [config.yaml](config.yaml) to change directories or training settings. Relative paths resolve from the repository root. Keep the number of batches per epoch divisible by the gradient accumulation interval.

| Default location | Contents |
|---|---|
| `datasets/` | Four LIBERO suites in HDF5 format |
| `checkpoints/best.pt` | Lowest validation action-flow MSE, with model weights, normalization statistics and text embeddings |
| `checkpoints/last.pt` | Latest model, optimizer and random states for automatic resume |
| `results/history.jsonl` | Per-epoch training and validation metrics |
| `results/eval-<hash>/` | Resumable episode log and final summary for each checkpoint |
| `results/policy-videos/` | Successful MP4 replays and their manifest |
| `.cache/` | Automatically downloaded simulator and generated LIBERO configuration |

Training resumes automatically when `last.pt` exists. For a new experiment, choose fresh checkpoint and results directories. Evaluation skips completed episodes for the same checkpoint. Its directory name uses the first 12 characters of the checkpoint SHA-256 digest.

The reported run used an RTX 4090, PyTorch 2.14.1+cu132 and torchvision 0.29.1+cu132. The results above come from the original training and evaluation runs.

## How the model works

- **Visual encoder.** A shared ResNet-18 trained from scratch processes the previous and current frames from the external and wrist cameras. Separate spatial-softmax heads produce 192-dimensional dynamics and task features.
- **Language conditioning.** A frozen MiniLM encoder produces a 384-dimensional instruction embedding. Residual FiLM modulates task features, which combine with the projected instruction to form one goal token per camera.
- **World prediction.** The world branch uses visual history, a 15-dimensional robot state and two clean actions to predict dynamics features two steps ahead. Attention masks block access to goal tokens and noisy policy actions.
- **Action generation.** A causal flow-matching policy reads history, goals, flow time and noisy actions. It cannot attend to the clean actions provided to the world branch.

Before optimization, the training script checks that changing the instruction or noisy actions leaves world predictions unchanged and that clean actions or future noisy tokens cannot affect earlier policy outputs.

## Training configuration

| Setting | Value |
|:--|:--|
| Demonstrations | 1,800 training and 200 validation, split by trajectory |
| Windows | 299,172 available for training and 960 fixed for validation |
| Sampling | Task-balanced sampling with replacement, 960,000 training draws |
| Transformer | 4 layers, 4 heads, width 192 |
| Batch | 32 windows × 2 accumulation steps = 64 effective |
| Schedule | 60 epochs × 500 minibatches = 15,000 optimizer updates |
| Optimizer | AdamW, peak learning rate 1e-4, weight decay 1e-4 |
| Learning rate | 5 epochs of linear warmup followed by 55 epochs of cosine decay |
| Precision | BF16 autocast, gradient norm clipped at 1.0 |
| Objective | Action-flow MSE + world MSE + 0.04 × subspace SIGReg |
| Regularization | 8 fixed 24-dimensional subspaces, 1,024 projections |
| Selected checkpoint | Epoch 59, validation action-flow MSE 0.497584 |

## Reproduction notes

This is an independent implementation based on the published description. The original authors did not produce the weights reported here.

- **Parameter count.** The implementation has 16,545,287 trainable parameters versus 16,437,605 reported in the paper. Including the frozen MiniLM encoder brings the implementation to 39,258,503 parameters. The checkpoint stores cached instruction embeddings, so it does not include the frozen encoder weights.
- **Data split.** We rank demonstrations within each task by a SHA-256 hash with split identifier 42 and hold out five per task. We require both the previous frame and a future frame two steps ahead. The resulting training window count differs from the 301,593 reported for Run A.
- **Implementation choices.** We use 32 spatial keypoints, a shared crop location within each minibatch and gradient propagation through the future visual target. The 10-step simulator warmup follows the comparison protocol in Appendix S6.4. Exact equivalence to the original implementation has not been verified.
- **Language reproducibility.** The recorded MiniLM revision was `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The training loader resolves the model by name. To reproduce that revision, pass it as the `revision` argument to both tokenizer and model loading calls in `jepa_dots/dataset.py`.

## Code guide

| File | Purpose |
|:--|:--|
| [jepa_dots/model.py](jepa_dots/model.py) | Vision backbone, latent heads, attention masks and regularization |
| [download_data.py](download_data.py) | Dataset download, integrity checks and simulator smoke test |
| [jepa_dots/dataset.py](jepa_dots/dataset.py) | Trajectory split, sampling, normalization and instruction embeddings |
| [train.py](train.py) | Optimization, validation, checkpointing and isolation checks |
| [evaluate.py](evaluate.py) | Parallel LIBERO simulation and batched policy inference |
| [render.py](render.py) | Record successful policy replays |
| [config.yaml](config.yaml) | Training settings and paths |
| [jepa_dots/utils.py](jepa_dots/utils.py) | Configure LIBERO and locate project files |
| [requirements.txt](requirements.txt) | Python dependencies |


