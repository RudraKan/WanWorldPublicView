# WanWorld: Long-Horizon Video Generation — Midterm Report

**Course:** CS 7641  
**Group 10**  
**Date:** March 2026  
**Mentor:** Bellamkonda, Vikranth  
**Award Eligibility:** [Opt-in]

---

## 1. Introduction / Background

### Topic Overview

This project builds a practical long-video generation pipeline on top of the **Wan 2.1** video diffusion model. Our core challenge is **temporal coherence**: current diffusion-based models produce high-quality short clips but degrade rapidly as generation length increases. We target generating coherent animated video content in the style of classic cartoons (Looney Toons / Tom & Jerry aesthetics), and are working toward a demonstrable output that sustains consistency over substantially longer time horizons than vanilla inference allows.

### Literature Review

Long video generation is a challenge in generative modeling which requires both visual quality and temporal coherence over long sequences. Early diffusion-based video generation approaches addressed this problem through the lens of latent compression. PVDM [1] and LVDM [2] project video into compact latent spaces to reduce computational cost. Phenaki [3] enables variable-length video generation from text by encoding video as causal token sequences.

In the world modeling domain, Ha & Schmidhuber's foundational World Models framework [4] established the idea of learning compact latent representations of environment dynamics. PlaNet [5] and DreamerV3 [6] extended this to planning and control, demonstrating that latent dynamics can support long-horizon rollouts.

Recent work has directly addressed rollout drift in autoregressive video diffusion. Self-Forcing [7] conditions the model on its own previously generated frames rather than ground truth during training, substantially improving temporal consistency at inference. Self-Forcing++ [8] extends this toward minute-scale generation, while Rolling Forcing [9] introduces end-to-end training via self-resampling to further close the train-inference gap.

### Dataset Description

Our team has downloaded several video datasets and consolidated them in Dropbox:

- **Looney Toons:** Public domain episodes; usable for training and distribution.
- **Superman:** Public domain episodes; usable for training and distribution.
- **Tom & Jerry:** Not in the public domain; used for internal research/training only, not to be redistributed.
- **Robomimic (toy dataset):** Robot manipulation videos used to validate the LoRA training pipeline before migrating to cartoon data.

**Dataset Link(s):**  
[Dropbox Dataset Link](https://www.dropbox.com/scl/fo/cugf23rk811pndchss6w7/ACZmpH00QH8ILdjx68TcxbQ?rlkey=j8ilut6quzy3yto2kp5ij8cam&e=1&st=fqmm40d3&dl=0)

**Password:** `ML2026`

---

## 2. Problem Definition

### Problem

Current diffusion-based video models (e.g., Wan 2.1) can generate high-quality short clips, but they struggle with **long-horizon video generation**. As video length increases, models exhibit:

- Temporal drift (changing object identity, lighting, layout)
- Inconsistent world state (objects teleport or deform)
- Visible discontinuities between generated chunks
- No persistent memory of scene or entities

In the cartoon domain, these issues are especially apparent because characters have strong, distinctive visual identities. A generated video that drifts away from a character's canonical appearance is immediately perceptible.

### Motivation

Long-form video generation is necessary for applications such as storytelling, simulation, and virtual worlds. However, existing models lack mechanisms for maintaining consistency over time.

Improving long-horizon temporal coherence:

- Moves video models closer to structured world modeling
- Provides a practical and reproducible generation pipeline
- Enables measurable evaluation of temporal consistency
- Satisfies course requirements through training + inference design

This project designs and evaluates a scalable pipeline around Wan 2.1 to improve long-video temporal consistency under realistic constraints.

---

## 3. Methods

### 3.1 Data Preprocessing / Preparation Methods

The following preprocessing steps have been implemented or are in progress:

1. **Video segmentation and frame extraction:** Raw video episodes are segmented into short clips (4–8 seconds) suitable for I2V training.

2. **Dataset formatting for I2V / LoRA training:** Clips are formatted into the training data structure expected by Wan2.1-Finetune for I2V conditioning.

3. **Caption generation / text annotation (in progress):** A caption pipeline using [Tarsier](https://github.com/bytedance/tarsier) is being set up to generate text descriptions for each clip, which will enable the I2V+Text conditioning mode in the next phase.

4. **Keyframe generation / selection (planned):** Keyframe generation using Nano Banana is planned to support I2V conditioning.

5. **Frame clustering for consistency analysis (in progress):** Character frames will be embedded using a pretrained visual encoder and clustered using K-Means to analyze visual consistency. This is being implemented as the unsupervised learning component.

### 3.2 ML Algorithms / Models Implemented

**Model 1: Standard Fine-Tuning on Wan 2.1 (run: `pear-meringue-7`) — Supervised Learning**

A standard (full parameter) fine-tuning run was executed on the Robomimic toy dataset as a baseline. This run trained for approximately 900 steps and serves as the comparison point for the LoRA approach.

**Model 2: LoRA Fine-Tuning on Wan 2.1 (run: `mango-pastry-6`) — Supervised Learning**

We apply Low-Rank Adaptation (LoRA) fine-tuning to the Wan 2.1 image-to-video model. LoRA was selected because:

- It is **parameter-efficient**: only a small number of rank-decomposition weight matrices are trained, making it feasible on PACE H200 GPUs within our allocation.
- It **preserves the base model's general capability** while adapting it to our target domain.
- The Wan2.1-Finetune codebase provides first-class LoRA support.

Training configuration: Robomimic dataset (toy validation), I2V conditioning (first frame as condition), standard diffusion denoising loss, PACE H200 GPUs, approximately 1000 steps.

Three conditioning modes are planned across the full project:

- **I2V (Image-to-Video):** Condition on first frame only — *implemented for midterm*
- **I+T→V (Image + Text to Video):** Condition on first frame and caption — *in progress*
- **Start + Goal + Text to Video:** Condition on first and last frame with text — *planned*

**Model 3: Test-Time Training (TTT) on Tom & Jerry — Supervised Learning (In Progress)**

We are actively implementing test-time training on the Tom & Jerry dataset, following the TTT-Video-DiT framework. Karmesh has installed the TTT repository and evaluated the model on 9-second Tom & Jerry prompt clips. Full training experiments are currently running. TTT adapts the model's weights at inference time using the model's own generated frames as a self-supervised signal, which is particularly relevant for our long-horizon consistency goal. Results will be reported in the final report.

### 3.3 Long-Horizon Generation / Consistency Techniques

- Chunked generation loop (generate in fixed-length segments, feed last N frames into next chunk)
- Keyframe anchoring
- Latent / frame caching
- Chunk boundary alignment
- Retry logic for bad chunks
- Self-forcing / roll-forcing (investigated)
- Selective resampling

### 3.4 Learning Methods

**Supervised Learning:**  
LoRA fine-tuning on Wan 2.1 under I2V conditioning. The model is trained to generate subsequent frames conditioned on the first frame using the standard diffusion denoising loss. A standard full fine-tune run (`pear-meringue-7`) is included as a baseline comparison.

**Unsupervised Learning:**  
Embedding-based frame clustering. Pretrained visual encoders (DINO/CLIP) will be used to compute frame embeddings, and K-Means clustering will measure character identity consistency. This is in progress.

### 3.5 Tools / Libraries

- Wan 2.1 codebase (`python generate.py ...`) and Wan2.1-Finetune
- PACE / VSCode Tunnel / Apptainer workflow
- [LightX2V](https://github.com/ModelTC/LightX2V) and [Wan2GP](https://github.com/deepbeepmeep/Wan2GP) (evaluated as alternative inference codebases)
- PyTorch, Hugging Face Transformers
- scikit-learn (K-Means clustering)
- DINO / CLIP (frame feature extraction)

---

## 4. Results and Discussion

### Quantitative Metrics

#### Training Loss: Standard Fine-Tune vs. LoRA

Both runs were trained on the Robomimic toy dataset (robot manipulation videos) to validate the pipeline before migrating to cartoon data. Training loss curves are shown below.

![Standard fine-tune loss curve (pear-meringue-7)](pear-loss.png)

![LoRA loss curve (mango-pastry-6)](mango-loss.png)

Both runs exhibit high-variance loss curves with periodic spikes, characteristic of diffusion model training on small datasets with limited visual diversity. The loss floor stabilizes across both runs, confirming that learning is occurring. A quantitative comparison between the two approaches will be conducted once both are evaluated on the cartoon dataset.

#### Demo Output Quality

Generated video clips from both fine-tuning runs on the toy dataset are shown below.

[Demo video](demo.mp4)

[Standard fine-tune video (pear-meringue-7)](fine_tune.mp4)

[LoRA video (mango-pastry-6)](lora.mp4)

#### TTT Experiments (In Progress)

Test-time training experiments on the Tom & Jerry dataset are currently running. An early Tom & Jerry clip generated with the base Wan 2.1 model is shown below as a pre-fine-tuning qualitative baseline. Full TTT results — including training loss curves, generated clip comparisons, and temporal consistency metrics — will be added upon completion.

[Tom & Jerry base model output](tj.mp4)

### Analysis

**Why the loss curves show high variance:**  
The Robomimic toy dataset is small and has limited visual diversity. Diffusion model training loss is inherently noisy due to random noise sampling at each step. The spiking behavior is expected and not indicative of training instability — the loss floor stabilizes across both runs, confirming learning is occurring.

**LoRA vs. standard fine-tuning — hypothesis for final report:**  
We expect LoRA to be the preferred approach for the cartoon dataset because it trains fewer parameters and is less likely to overfit to a small dataset. A quantitative comparison between the two approaches will be reported once both are run on the cartoon data.

**Temporal consistency — planned evaluation:**  
Cosine similarity between consecutive frame embeddings will be computed over generated clips to measure temporal drift. Frame clustering (K-Means on DINO/CLIP embeddings) will evaluate character identity consistency. These measurements are pending completion of the cartoon dataset training runs.

### Current Limitations

- The toy dataset (robot manipulation) is visually very different from cartoons — these runs validate the pipeline, not the final domain output.
- The caption pipeline is not yet complete, limiting I+T conditioning experiments.
- Clustering analysis on cartoon character frames is in progress.
- TTT results on Tom & Jerry are pending.

### Next Steps

1. **Complete TTT experiments on Tom & Jerry** and report loss curves, generated clip quality, and temporal consistency metrics compared to the LoRA baseline.
2. **Migrate LoRA training to the full Tom & Jerry / Looney Toons cartoon dataset** and report updated loss curves and output quality.
3. **Complete caption pipeline (Tarsier)** and begin I+T conditioning experiments.
4. **Run frame clustering analysis** on cartoon frames — compute Silhouette Scores for real footage vs. generated clips from both LoRA and TTT.
5. **Extend long-horizon evaluation** — run 5–10 minute generation rollouts and report temporal cosine similarity over the full clip.
6. **Investigate Self-Forcing conditioning** integration with the fine-tuned model to further reduce chunk-boundary drift.
7. **Open-source release** with README, demo script, and sample outputs.

---

## 5. References

All references have matching in-text citations in the body of the report.

[1] S. Yu, K. Sohn, S. Kim, and J. Shin, "Video Probabilistic Diffusion Models in Projected Latent Space," arXiv.org, 2023. https://arxiv.org/abs/2302.07685 (accessed Feb. 26, 2026).

[2] Y. He, T. Yang, Y. Zhang, Y. Shan, and Q. Chen, "Latent Video Diffusion Models for High-Fidelity Long Video Generation," arXiv.org, 2022. https://arxiv.org/abs/2211.13221

[3] R. Villegas et al., "Phenaki: Variable Length Video Generation From Open Domain Textual Description," arXiv.org, Oct. 05, 2022. https://arxiv.org/abs/2210.02399

[4] D. Ha and J. Schmidhuber, "World Models," World Models, vol. 1, no. 1, p. e10, 2018, doi: https://doi.org/10.5281/zenodo.1207631.

[5] D. Hafner et al., "Learning Latent Dynamics for Planning from Pixels," arXiv:1811.04551 [cs, stat], Jun. 2019. https://arxiv.org/abs/1811.04551

[6] D. Hafner, J. Pasukonis, J. Ba, and T. Lillicrap, "Mastering Diverse Domains through World Models," arXiv.org, Jan. 10, 2023. https://arxiv.org/abs/2301.04104

[7] X. Huang, Z. Li, G. He, M. Zhou, and E. Shechtman, "Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion," arXiv.org, 2025. https://arxiv.org/abs/2506.08009 (accessed Feb. 26, 2026).

[8] J. Cui et al., "Self-Forcing++: Towards Minute-Scale High-Quality Video Generation," arXiv.org, 2025. https://arxiv.org/abs/2510.02283 (accessed Feb. 26, 2026).

[9] K. Liu, W. Hu, J. Xu, Y. Shan, and S. Lu, "Rolling Forcing: Autoregressive Long Video Diffusion in Real Time," arXiv.org, 2025. https://arxiv.org/abs/2509.25161 (accessed Feb. 26, 2026).
