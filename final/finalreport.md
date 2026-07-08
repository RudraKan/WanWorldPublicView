# WanWorld: Long-Horizon Video Generation - Final Report

**Course:** CS 7641 

**Group 10**  
**Date:** April 2026  
**Members:** Zelin Zhao, Yixin Zhang, Yi Gan, Rudra Kanani, Karmesh Yadav  
**Mentor:** Bellamkonda, Vikranth  
**Award Eligibility:** Opt-in

---

## 1. Introduction / Background

### Topic Overview

This project builds a practical long-video generation pipeline on top of the **Wan 2.1** video diffusion model. The core challenge is **temporal coherence**: current diffusion-based models produce high-quality short clips but degrade rapidly as generation length increases. We target generating coherent animated video in the style of classic cartoons (Tom & Jerry / Looney Tunes), with the goal of sustaining visual consistency over much longer durations than standard inference allows.

World models are a hot topic in machine learning research, as AI is shifting from static understanding to dynamic simulation, with key applications in autonomous systems and robotics [LeCun, 2022]. Long-term video generation is a core component of world models. A model cannot simulate an environment if it cannot maintain visual coherence across time.

### Literature Review

Long video generation requires both visual quality and temporal coherence over extended sequences. Early diffusion-based approaches addressed this through latent compression. PVDM [1] and LVDM [2] project video into compact latent spaces to reduce computational cost. Phenaki [3] enables variable-length video generation from text using causal token sequences.

In the world modeling domain, Ha and Schmidhuber's World Models framework [4] established the idea of learning compact latent representations of environment dynamics. PlaNet [5] and DreamerV3 [6] extended this to planning and control, showing that latent dynamics can support long-horizon rollouts.

Recent work has directly addressed rollout drift in autoregressive video diffusion. Self-Forcing [7] conditions the model on its own previously generated frames rather than ground truth during training, improving temporal consistency at inference. Self-Forcing++ [8] extends this toward minute-scale generation, while Rolling Forcing [9] introduces end-to-end training via self-resampling to further close the train-inference gap.

The Test-Time Training (TTT) paradigm [10] offers a complementary direction. Rather than modifying the training procedure, TTT replaces transformer self-attention with layers whose hidden states are themselves small neural networks, enabling more expressive long-context representations at inference.

### Dataset Description

Our team collected several video datasets:

- **Tom & Jerry:** First 100 episodes of the classic cartoon. **Primary training dataset.** Not in the public domain; used for internal research only, not to be redistributed.
- **Looney Tunes:** Public domain episodes; usable for training and distribution. Supplementary dataset.
- **Superman:** Public domain episodes; usable for training and distribution. Supplementary dataset.
- **Robomimic (toy dataset):** Robot manipulation videos used to validate the training pipeline before migrating to cartoon data.

**Dataset Link:**  
[Dropbox Dataset Link](https://www.dropbox.com/scl/fo/cugf23rk811pndchss6w7/ACZmpH00QH8ILdjx68TcxbQ?rlkey=j8ilut6quzy3yto2kp5ij8cam&e=1&st=fqmm40d3&dl=0)  
**Password:** `ML2026`

---

## 2. Problem Definition

### Problem

Current diffusion-based video models (e.g., Wan 2.1) generate high-quality short clips but struggle with **long-horizon video generation**. As video length increases, models exhibit:

- Temporal drift (changing object identity, lighting, or layout)
- Inconsistent world state (objects that teleport or deform)
- Visible discontinuities between generated chunks
- No persistent memory of scene or entities

These issues are especially visible in cartoons, where characters have strong, distinctive visual identities. Any drift from a character's canonical appearance is immediately noticeable. Standard transformer self-attention also scales quadratically with sequence length, making it computationally intractable for truly long video contexts.

### Motivation

Long-form video generation is needed for storytelling, simulation, and virtual world applications, but existing models lack mechanisms for maintaining consistency over time. Improving long-horizon temporal coherence:

- Moves video models closer to structured world modeling
- Provides a practical and reproducible generation pipeline
- Enables measurable evaluation of temporal consistency
- Demonstrates the value of parameter-efficient fine-tuning (LoRA) and novel architectural approaches (TTT) for video generation

This project designs and evaluates a scalable pipeline around Wan 2.1 to improve long-video temporal consistency under realistic GPU resource constraints.

---

## 3. Methods

### 3.1 Data Preprocessing Methods

The following preprocessing steps were fully implemented for the final report.

**1. Scene Detection and Clip Segmentation**

Raw video episodes are split at scene boundaries using `ffmpeg`'s built-in scene detection (`select='gt(scene,0.4)'`). Each scene is then split into **3-second clips**. This length matches the Wan 2.1 model's native generation window and keeps training samples short enough for GPU memory. Scene boundary detection also prevents clips that span a hard cut from contaminating training data.

**2. Caption Generation (Tarsier)**

Per-clip text captions are generated using the **Tarsier** vision-language model [11], developed by ByteDance Research. Tarsier produces detailed descriptions of each 3-second segment, covering character actions, scene setting, and object positions. These captions are used as conditioning inputs for the Image+Text-to-Video (I+T→V) training mode of Wan 2.1.

**3. Scene Summary and Script Generation (GPT-OSS-120B)**

We use **GPT-OSS-120B** to generate two types of higher-level annotations: (a) a **scene-level summary** aggregating information across consecutive clips in the same scene, and (b) a **narrative script** describing the episode-level story arc and character motivations. These richer annotations give the model better context during long-horizon rollout, allowing it to be steered by both local appearance and global narrative.

**4. Frame Extraction for Unsupervised Analysis**

Frames were extracted from Tom & Jerry episodes at approximately **1 frame per second** using `ffmpeg`. This rate balances computational cost against temporal coverage and yields roughly 500 frames per episode.

**5. CLIP Embedding Extraction**

Extracted frames were passed through **CLIP ViT-B/32** to produce 512-dimensional embeddings per frame. CLIP was chosen because it captures both low-level visual features (color, texture) and high-level semantic content (scene type, object identity), making it well-suited for evaluating temporal consistency in animated content.

---

### 3.2 ML Algorithms / Models

#### Model 1: Unsupervised Learning - CLIP + K-Means Clustering

**Motivation and Design**

Since there are no ground-truth labels for "correct" video consistency, evaluating temporal and visual coherence requires an unsupervised approach. We apply K-Means clustering to CLIP embeddings of extracted frames to assess whether real Tom & Jerry footage forms meaningful visual clusters. This establishes a real-video baseline that generated video can be compared against.

K-Means was chosen for its simplicity and interpretability. We set **k = 4** to produce a coarse grouping that avoids both over-segmentation (too many clusters) and under-segmentation (no meaningful structure).

**Pipeline**

1. Extract frames from Tom & Jerry episodes (~1 fps), yielding ~500 frames per episode
2. Compute CLIP ViT-B/32 embeddings (512-dim)
3. Apply K-Means (k=4) using scikit-learn `KMeans`
4. Reduce to 2D via PCA for visualization
5. Evaluate using Silhouette Score (visual cluster structure) and consecutive-frame Cosine Similarity (temporal smoothness)

**Why This Is Appropriate**

There are no labels for "visually consistent" cartoon frames. Unsupervised clustering lets us discover the natural visual structure of real episodes. If the same pipeline applied to generated video produces lower silhouette scores or lower cosine similarity, that signals identity inconsistency or temporal drift in the generated output.

---

#### Model 2: Standard Full Fine-Tuning on Wan 2.1 (Run: `pear-meringue-7`) - Supervised Learning

**Motivation and Design**

Full fine-tuning updates **all model weights**, providing the highest degree of domain adaptation. We treat this as the quality upper bound. It is expected to produce better perceptual results than LoRA due to its full expressive capacity, but at a significantly higher GPU memory cost.

**Architecture**

Wan 2.1 uses a **Diffusion Transformer (DiT)** architecture with N DiT blocks, each containing:
- A Wan-Encoder that maps input frames into a latent space
- Cross-attention layers conditioned on text embeddings from the **umT5** text encoder
- N DiT blocks performing joint spatio-temporal denoising
- A Wan-Decoder mapping denoised latents back to pixel space

In full fine-tuning, all parameters across the encoder, DiT blocks, and decoder are updated.

![Wan 2.1 DiT architecture diagram](wanArch.png)

**Training Configuration**

- Dataset: Robomimic toy dataset (pipeline validation); then migrated to Tom & Jerry cartoon clips
- Conditioning: Image-to-Video (I2V), first frame as visual condition
- Loss: Standard diffusion denoising loss
- Hardware: PACE H200 GPUs
- Steps: ~900 steps (run: `pear-meringue-7`)

---

#### Model 3: LoRA Fine-Tuning on Wan 2.1 (Run: `mango-pastry-6`) - Supervised Learning

**Motivation and Design**

Low-Rank Adaptation (LoRA) trains only small rank-decomposition adapter matrices while keeping the base Wan 2.1 weights **frozen**. For each target weight matrix W, LoRA adds a trainable update dW = A*B, where A is d x r and B is r x k, with rank r much smaller than min(d, k). The adapter weights can be merged back into the base model at inference with no added latency.

LoRA was selected because:
- It is **parameter-efficient**: only the low-rank adapter matrices are trained, reducing VRAM requirements compared to full fine-tuning
- It **preserves the base model's general capability** while adapting to the cartoon domain
- It is less prone to overfitting on a small dataset
- The Wan2.1-Finetune codebase provides first-class LoRA support

**Architecture**

LoRA adapters are inserted into the Self-Attention (W_SA), Cross-Attention (W_CA), and Feed-Forward Network (W_FFN) layers of each DiT block. Only the LoRA A and B matrices are updated during training; all base weights stay frozen.

![LoRA adapter architecture diagram](lora10.png)

**Training Configuration**

- Dataset: Robomimic toy dataset, then migrated to Tom & Jerry cartoon clips
- Conditioning: I2V (first frame), extended to I+T→V (first frame + caption)
- Loss: Standard diffusion denoising loss
- Hardware: PACE H200 GPUs
- Steps: ~1000 steps (run: `mango-pastry-6`)

**Conditioning modes implemented:**

| Mode | Condition Inputs | Status |
|---|---|---|
| I2V | First frame only | Complete |
| I+T→V | First frame + Tarsier caption | Complete (final) |
| Start + Goal + Text | First frame + last frame + text | Planned / In Progress |

---

#### Model 4: Test-Time Training (TTT) - Supervised Learning (Novel Architectural Approach)

**Motivation and Design**

Both full fine-tuning and LoRA rely on the base transformer architecture, where self-attention scales quadratically with sequence length. This becomes computationally intractable for long-horizon video. **TTT** addresses this by replacing self-attention with TTT layers whose hidden states are themselves small neural networks. This makes them more expressive than fixed-size KV caches and more efficient than full attention over long sequences.

TTT is especially relevant here because the TTT layer maintains a compact but adaptive representation of the full video context, allowing the model to reference character appearance and scene state from much earlier in the sequence.

**Architecture**

Each TTT block contains:
- A **LayerNorm** at input
- A **Local Attention** sub-layer (efficient windowed attention over a short local context)
- A **TTT Layer** (global long-context representation; hidden state is a mini neural network updated online)
- A **Gate** combining local and global outputs

The model processes video in **3-second segments**, with each segment handled by Local Attention. The TTT layer spans the full one-minute (or longer) context, maintaining a compressed state across all segments.

![TTT layer architecture and long-context segment diagram](TTT.png)

**Training Configuration**

- Repository: TTT-Video-DiT framework (installed and evaluated by Karmesh)
- Dataset: Tom & Jerry cartoon clips (100 episodes)
- Hardware: Skynet GPUs
- Initial evaluation: 9-second prompt clips; full training experiments subsequently completed

---

### 3.3 Long-Horizon Generation Techniques

The WanWorld pipeline also incorporates several techniques for maintaining coherence across chunk boundaries during long-horizon rollout:

- **Chunked generation loop:** Generate in fixed-length segments and feed the last N frames of each chunk as visual conditioning into the next
- **Keyframe anchoring:** Periodically inject reference keyframes to prevent identity drift
- **Latent / frame caching:** Cache intermediate latent representations for reuse across adjacent chunks
- **Chunk boundary alignment:** Align the last frame of each chunk with the first frame of the next to reduce visible seams
- **Retry logic:** Automatically detect low-quality chunks and regenerate them
- **Self-forcing / Rolling Forcing:** Investigated as a training-side complement to reduce the train-inference gap

---

## 4. Results and Discussion

### 4.1 Unsupervised Learning Results (CLIP + K-Means)

#### Quantitative Results

| Metric | Value | Interpretation |
|---|---|---|
| Silhouette Score (k=4) | **0.0666** | Weak cluster separation; high visual variability across frames |
| Cosine Similarity (mean, real video) | **0.90 - 0.92** | High temporal consistency; smooth frame-to-frame transitions |

#### PCA Visualization of Frame Clusters

![PCA projection of CLIP frame embeddings with K-Means clusters](clusters.png)

The PCA projection reveals significant overlap between clusters along the first two principal components (PC1: 13.8% variance, PC2: 6.3% variance). Clusters are not cleanly separated in this 2D space, which is consistent with the low silhouette score of 0.0666.

#### Consecutive-Frame Cosine Similarity Over Time

![Consecutive-frame cosine similarity over time](cosine.png)

Real Tom & Jerry footage maintains high frame-to-frame similarity (0.90-0.92) across all three episodes. Sharp dips to around 0.5-0.6 correspond to hard scene cuts. These dips are expected and reflect genuine scene transitions rather than model-induced drift.

#### Interpretation

The low silhouette score does **not** mean the clustering or pipeline is wrong. It reflects the genuine **high visual variability** of the Tom & Jerry dataset. Across 100 episodes, backgrounds, lighting, and character poses vary enormously. The clusters capture broad scene categories (e.g., indoor kitchen vs. outdoor chase), but clean separation is not achievable because intra-cluster variance is inherently high.

The high cosine similarity (0.90-0.92) confirms that **real videos are temporally consistent**: within a given scene, frames change slowly and smoothly. This sets a clear **upper bound** for well-generated video. We expect LoRA and TTT outputs to approach, but not fully match, this baseline.

This pipeline serves two roles:
1. Baseline characterization of real-video visual structure
2. Comparative evaluation tool: applying the same CLIP + K-Means + cosine similarity pipeline to generated video reveals how much temporal drift each model introduces

---

### 4.2 Supervised Learning Results

#### Training Loss: Full Fine-Tuning vs. LoRA

Both runs were initially trained on the Robomimic toy dataset to validate the pipeline before migrating to cartoon data.

![Full fine-tune training loss curve](../midterm/pear-loss.png)

![LoRA training loss curve](../midterm/mango-loss.png)

Both runs show high-variance loss curves with periodic spikes, which is characteristic of diffusion model training on small datasets. The loss floor stabilizes for both runs, confirming that learning is occurring.

#### TTT Training Loss on Tom & Jerry

![TTT training loss curve on Tom & Jerry](TTTloss.png)

The TTT model converges to a stable training loss of approximately 0.20 after an initial warm-up period. The high-frequency variance around the smoothed curve is consistent with normal diffusion training dynamics and does not indicate instability.

#### Generated Video Outputs

**Full Fine-Tune (Robomimic - pipeline validation):**

<video controls width="720">
  <source src="../midterm/fine_tune.mp4" type="video/mp4">
</video>

**LoRA Fine-Tune (Robomimic - pipeline validation):**

<video controls width="720">
  <source src="../midterm/lora.mp4" type="video/mp4">
</video>

**TTT - Tom & Jerry Generated Frame:**

<video controls width="720">
  <source src="finalTJ.mp4" type="video/mp4">
</video>

**Base Wan 2.1 (Pre-Fine-Tuning Qualitative Baseline):**

<video controls width="720">
  <source src="../midterm/tj.mp4" type="video/mp4">
</video>

---

### 4.3 Quantitative Metrics Summary

| Metric | Description | Applicable Models |
|---|---|---|
| **Training Loss** | Diffusion denoising loss (MSE in noise space) | Full FT, LoRA, TTT |
| **Silhouette Score** | Cluster separation quality of CLIP frame embeddings | K-Means (Unsupervised) |
| **Consecutive-Frame Cosine Similarity** | Mean CLIP embedding similarity between adjacent frames | All models |
| **FVD (Frechet Video Distance)** | Distribution-level perceptual video quality | Full FT, LoRA, TTT |
| **CLIP Score** | Semantic alignment between generated video and text prompt | Full FT, LoRA, TTT |

Full per-model quantitative results for FVD and CLIP Score are pending completion of the final evaluation runs. Cosine similarity results for real video are reported in section 4.1, and the model comparison in section 4.4 will be updated as generated video evaluation is completed.

---

### 4.4 Model Comparison: Strengths, Tradeoffs, and Limitations

| | K-Means + CLIP (Unsupervised) | Full Fine-Tuning | LoRA Fine-Tuning | TTT |
|---|---|---|---|---|
| **Role** | Evaluation / analysis tool | Quality upper bound | Parameter-efficient domain adaptation | Long-horizon consistency |
| **Strengths** | No labels required; interpretable; establishes real-video baseline | Maximum domain adaptation; highest perceptual quality ceiling | GPU-efficient; preserves base model priors; less overfitting risk | Handles long context without quadratic attention cost; adaptive state |
| **Limitations** | Cannot generate video; only evaluates structure | High VRAM; overfitting risk on small datasets; slow | Lower adaptation capacity than full fine-tuning | Complex to implement; slower per step than LoRA; less established codebase |
| **GPU Cost** | Inference only (low) | Very High | Medium | High (training); Linear (inference) |
| **Temporal Consistency** | Real video: 0.90-0.92 cosine sim | Next Step | Next Step | Next Step |

#### Key Observations

**Full Fine-Tuning vs. LoRA:** Full fine-tuning updates all ~14B parameters of Wan 2.1, giving maximum expressivity but also the highest overfitting risk on a 100-episode dataset. LoRA constrains the update through low-rank adapters, which regularizes adaptation and is expected to generalize better to unseen prompts. On the toy dataset, both approaches reach similar loss floors, but LoRA does so with a fraction of the trainable parameter count.

**LoRA vs. TTT:** LoRA improves domain adaptation, making the model generate more cartoon-like content, but does not change the model's context window. It still operates on fixed-length chunks. TTT addresses this limitation directly by enabling efficient long-range context modeling. We expect TTT to show greater improvement in long-horizon metrics (cosine similarity over 60+ second generations), at the cost of higher implementation complexity and slower training.

**Unsupervised (K-Means) Role:** The K-Means component is not a generative model; it is an evaluation tool. Its value is in establishing a label-free benchmark for what good temporal consistency looks like in real cartoon footage. When applied to LoRA or TTT outputs, deviations from the real-video baseline quantify how much temporal drift each approach introduces.

---

### 4.5 Analysis: Why Each Model Performs As It Does

**K-Means Silhouette Score (0.0666):** The low score reflects genuine dataset complexity, not a pipeline failure. Tom & Jerry episodes span a wide variety of settings including kitchens, outdoor gardens, and city streets, making clean cluster separation in CLIP space inherently difficult.

**High Cosine Similarity in Real Video (0.90-0.92):** Real cartoons are animated at 24 fps with deliberate continuity. Even at our 1 fps sampling rate, adjacent frames are visually very similar within a scene. The sharp dips at scene boundaries confirm that the metric correctly identifies genuine visual discontinuities.

**TTT Loss Convergence (~0.20):** The TTT model converges to a stable denoising loss of approximately 0.20 on Tom & Jerry. This is higher than expected from a model trained on a larger dataset, reflecting the domain adaptation challenge. The loss plateaus cleanly, confirming stable learning without catastrophic forgetting.

**Full FT vs. LoRA Loss Curves:** Both show high-variance spikes, which is normal for diffusion training since the loss at each step depends on the randomly sampled noise level. The smoothed curves confirm stable downward trends for both approaches.

---

### 4.6 Next Steps

1. **Complete quantitative comparison** of LoRA vs. TTT vs. Full Fine-Tuning on the cartoon dataset using FVD, CLIP Score, and long-horizon cosine similarity over 60-second rollouts.

2. **Apply the CLIP + K-Means pipeline to generated video** from LoRA and TTT, and compare silhouette scores and cosine similarity to the real-video baseline (0.0666 / 0.90-0.92). Lower values will quantify each model's temporal drift.

3. **Complete I+T→V conditioning experiments** using Tarsier captions and GPT-OSS-120B scene summaries. Richer text conditioning is expected to improve character identity consistency by providing explicit semantic anchors for Tom and Jerry.

4. **Extend long-horizon rollout evaluation** to 5-10 minute generation sequences using the chunked generation loop, and report cosine similarity over time to measure how quickly each model degrades.

5. **Investigate Self-Forcing conditioning** integration with the LoRA-fine-tuned model to reduce the train-inference gap during long-horizon rollout.

6. **Open-source release** with a README, demo script, and sample generated outputs in the project GitHub repository.

---

## 5. References

[1] S. Yu, K. Sohn, S. Kim, and J. Shin, "Video Probabilistic Diffusion Models in Projected Latent Space," arXiv.org, 2023. https://arxiv.org/abs/2302.07685

[2] Y. He, T. Yang, Y. Zhang, Y. Shan, and Q. Chen, "Latent Video Diffusion Models for High-Fidelity Long Video Generation," arXiv.org, 2022. https://arxiv.org/abs/2211.13221

[3] R. Villegas et al., "Phenaki: Variable Length Video Generation From Open Domain Textual Description," arXiv.org, Oct. 05, 2022. https://arxiv.org/abs/2210.02399

[4] D. Ha and J. Schmidhuber, "World Models," World Models, vol. 1, no. 1, p. e10, 2018, doi: https://doi.org/10.5281/zenodo.1207631.

[5] D. Hafner et al., "Learning Latent Dynamics for Planning from Pixels," arXiv:1811.04551 [cs, stat], Jun. 2019. https://arxiv.org/abs/1811.04551

[6] D. Hafner, J. Pasukonis, J. Ba, and T. Lillicrap, "Mastering Diverse Domains through World Models," arXiv.org, Jan. 10, 2023. https://arxiv.org/abs/2301.04104

[7] X. Huang, Z. Li, G. He, M. Zhou, and E. Shechtman, "Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion," arXiv.org, 2025. https://arxiv.org/abs/2506.08009

[8] J. Cui et al., "Self-Forcing++: Towards Minute-Scale High-Quality Video Generation," arXiv.org, 2025. https://arxiv.org/abs/2510.02283

[9] K. Liu, W. Hu, J. Xu, Y. Shan, and S. Lu, "Rolling Forcing: Autoregressive Long Video Diffusion in Real Time," arXiv.org, 2025. https://arxiv.org/abs/2509.25161

[10] K. Dalal et al., "One-Minute Video Generation with Test-Time Training," in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025. https://arxiv.org/abs/2504.05298

[11] L. Yuan, J. Wang, H. Sun, Y. Zhang, and Y. Lin, "Tarsier2: Advancing Large Vision-Language Models from Detailed Video Description to Comprehensive Video Understanding," arXiv:2501.07888, ByteDance Research, 2025. https://arxiv.org/abs/2501.07888
