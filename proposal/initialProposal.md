

# Project Proposal 

**Course:** CS 7641  
**Group 10**   
**Date:**   
**Mentor:** Bellamkonda, Vikranth  
**Award Eligibility:** [Opt-in]

## 1. Introduction / Background

### Topic Overview
This project is based on the **Wan video generation model**. Our team is interested in long video generation and temporal coherence, and we are exploring how to build a practical pipeline that can generate longer videos while maintaining consistency over time. We discussed a long-term target of generating a demo video lasting over one hour in a generated virtual world, along with a well-documented open-source project. We now treat this as an **aspirational direction**, and the actual implementation scope is still being finalized.

## ✅ Literature Review Links

Long video generation is a fundamental challenge in generative modeling which requires both visual quality and temporal coherence over long sequences. Early diffusion-based video generation approaches addressed this problem through the lens of latent compression. PVDM [1] and LVDM [2] projects video into a compact 2 dimensional latent space to reduce the computational cost. Phenaki [3] takes a different approach which enables video generation of variable-length from text by encoding video as causal token sequences.

Another line of work has been conducted in the world modelling domain. Ha & Schmidhuber's[4]  foundational World Models framework established the idea of learning compact latent representations of environment dynamics. Works like PlaNet[5] and DreamerV3[6] extended this to the domain of planning and control, demonstrating that learned latent dynamics can support long-horizon rollouts with stability.

More recent work has tried to directly tackle the problems of rollout drift in autoregressive video diffusion. Self-Forcing[7] addresses the issue of compounding error by conditioning the model on its own previously generated frames rather than ground truth during training, thus substantially improving temporal consistency at inference. Self-Forcing++[8] extends this toward minute-scale generation, while Rolling Forcing[9] introduces end-to-end training via self-resampling to further close this gap.


### ✅ Dataset Description
Our team has downloaded several video and script data sets and have consilidated them into dropbox:

- Looney Toons: This data set consists of several looney toons episodes in the public domain
- Superman: This data set also consists of public domain superman episodes
- Tom & Jerry: This data set is not in the public domain and should not be distributed
**✅ Dataset Link(s):**  
[Dropbox Dataset Link](https://www.dropbox.com/scl/fo/cugf23rk811pndchss6w7/ACZmpH00QH8ILdjx68TcxbQ?rlkey=j8ilut6quzy3yto2kp5ij8cam&e=1&st=fqmm40d3&dl=0)

**Password:** `ML2026`
---

## 2. Problem Definition  

### ✅ Problem  

Current diffusion-based video models (e.g., Wan) can generate high-quality short clips, but they struggle with **long-horizon video generation**. As video length increases, models exhibit:

- Temporal drift (changing object identity, lighting, layout)  
- Inconsistent world state (objects teleport or deform)  
- Visible discontinuities between generated chunks  
- No persistent memory of scene or entities  

As a result, generating long, coherent videos remains an open challenge.

---

### ✅ Motivation  

Long-form video generation is necessary for applications such as storytelling, simulation, and virtual worlds. However, existing models lack mechanisms for maintaining consistency over time.

Improving long-horizon temporal coherence:

- Moves video models closer to structured world modeling  
- Provides a practical and reproducible generation pipeline  
- Enables measurable evaluation of temporal consistency  
- Satisfies course requirements through training + inference design  

This project aims to design and evaluate a scalable pipeline around Wan to improve long-video temporal consistency under realistic constraints.

---

## 3. Methods 

### 3.1 ✅ Data Preprocessing / Preparation Methods (candidate list)
The team has discussed or implied the following preprocessing/preparation steps:

1. **Video data download / collection workflow** (including cloud-hosted sources and file transfer)
2. **Caption generation / text annotation support** (e.g., Tarsier was mentioned as future work)
3. **Keyframe generation / selection** (key frame generation with nano banana)
4. **Clustering methods on images** (possible easier path than TTT)
5. **Dataset formatting for I2V / LoRA training**

### 3.2 ✅ ML Algorithms / Models (candidate list)

1. **Wan 2.1** (base video generation model)
2. **LoRA training and inference** ( for training requirement)
3. **I2V fine-tuning / standard I2V training** 
4. **TTT-related methods / test-time training ideas** (investigated, but feasibility may be limited)
5. **Clustering methods on images** (possible easier approach)

### 3.3 Long-horizon generation / consistency techniques (plan from rough draft)
- chunked generation loop
- feeding last frames into next chunk
- minimal world state (scene / entities / time)
- keyframe anchoring
- latent / frame caching
- chunk boundary alignment
- retry logic for bad chunks
- self-forcing / roll-forcing
- selective resampling


### ✅ 3.4 Learning Methods
**Supervised Learning:**
We will perform LoRA fine-tuning on Wan under three conditional generation settings:

- Image-to-Video (I2V): Condition on the first frame(s) and train the model to generate subsequent frames using the standard diffusion denoising loss. This helps us continue doing chunked video generation.
- Image + Text to Video (I+T→V): Condition on initial frame(s) and caption text to improve both visual and semantic consistency across time.
- Start-Image + Goal-Image + Text to Video: Condition on both a start frame and a later goal frame (with optional text) to generate intermediate frames. This introduces long-range structure and encourages trajectory-level coherence.

**Unsupervised Learning:**
We will explore unsupervised techniques to measure and improve temporal consistency:
- Embedding-based temporal similarity: Use pretrained visual encoders to compute frame embeddings and evaluate drift via cosine similarity across time. This will help us find frames that need more intermediate frames.

### 3.5 Planned Tools / Libraries (known so far)
- Wan codebase (`python generate.py ...`)
- PACE / VSCode Tunnel / Apptainer workflow 
---

## 4. Potential Results and Discussion 

### ✅  Quantitative Metrics (to be finalized)
We will define metrics after finalizing the exact project scope and dataset:
To align with standard ML evaluation practices (e.g., classification, regression, and similarity metrics) here are potential metrics:

1. **Consistency Accuracy (Classification-style Metric)**  
   - % of frames where object/scene identity remains consistent  
   - Reported using: Accuracy / Precision / Recall / F1-score (if applicable)

2. **Temporal Error (Regression-style Metric)**  
   - Frame-to-frame difference score  
   - Reported using: Mean Absolute Error (MAE) or Mean Squared Error (MSE)

3. **Similarity Score (Embedding-based Metric)**  
   - Average similarity between consecutive frame representations  
   - Reported using: Cosine similarity or comparable distance metric

4. **Quality Score (Distribution-based Metric)**  
   - Perceptual quality comparison between real and generated data  
   - Reported using: FID or related generative metric

### Evaluation Strategy  

- Define a baseline (standard chunked generation).  
- Compare against our improved long-horizon pipeline.  
- Report aggregated metrics over validation samples.  
- Include both quantitative scores and qualitative examples.  

Final metric definitions and exact implementations will be determined after the dataset and task formulation are finalized.

### ✅ Project Goals 
- Build a working project pipeline around the Wan model
- Include a **training component**
- Produce a project demo artifact (report + [video/pipeline outputs depending final scope])
- Document setup and workflow clearly

### Expected Results (tentative)
At this stage, expected results are still being discussed. We expect the final project scope to balance:
- feasibility within course timeline,
- required training content,
- and a demonstrable output.

---

## 5. References (IEEE Format)
 All reference in this section must have a matching in-text citation in the body of your proposal text.

[1]S. Yu, K. Sohn, S. Kim, and J. Shin, “Video Probabilistic Diffusion Models in Projected Latent Space,” arXiv.org, 2023. https://arxiv.org/abs/2302.07685 (accessed Feb. 26, 2026).<br>
‌[2]Y. He, T. Yang, Y. Zhang, Y. Shan, and Q. Chen, “Latent Video Diffusion Models for High-Fidelity Long Video Generation,” arXiv.org, 2022. https://arxiv.org/abs/2211.13221<br>
[3]R. Villegas et al., “Phenaki: Variable Length Video Generation From Open Domain Textual Description,” arXiv.org, Oct. 05, 2022. https://arxiv.org/abs/2210.02399<br>
[4]D. Ha and J. Schmidhuber, “World Models,” World Models, vol. 1, no. 1, p. e10, 2018, doi: https://doi.org/10.5281/zenodo.1207631.<br>
[5]D. Hafner et al., “Learning Latent Dynamics for Planning from Pixels,” arXiv:1811.04551 [cs, stat], Jun. 2019, Available: https://arxiv.org/abs/1811.04551<br>
[6]D. Hafner, J. Pasukonis, J. Ba, and T. Lillicrap, “Mastering Diverse Domains through World Models,” arXiv.org, Jan. 10, 2023. https://arxiv.org/abs/2301.04104<br>
[7]X. Huang, Z. Li, G. He, M. Zhou, and E. Shechtman, “Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion,” arXiv.org, 2025. https://arxiv.org/abs/2506.08009 (accessed Feb. 26, 2026).<br>
[8]J. Cui et al., “Self-Forcing++: Towards Minute-Scale High-Quality Video Generation,” arXiv.org, 2025. https://arxiv.org/abs/2510.02283 (accessed Feb. 26, 2026).<br>
[9]K. Liu, W. Hu, J. Xu, Y. Shan, and S. Lu, “Rolling Forcing: Autoregressive Long Video Diffusion in Real Time,” arXiv.org, 2025. https://arxiv.org/abs/2509.25161 (accessed Feb. 26, 2026).<br>
