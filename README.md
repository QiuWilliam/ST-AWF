<div align="center">

<h1>ST-AWF: Spatial-temporal Attributes Enhanced Prompt Weighting and Fusion for Video Recognition</h1>

<p>
  <strong>NeurIPS 2026</strong>
</p>

<p>
  <a href="https://github.com/QiuWilliam"><strong>Weilin Qiu</strong></a><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Kaiyan Cao</strong><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Andy Jin-Hua Ma</strong><sup>1,2,3,&dagger;</sup>
</p>

<p>
  <sup>1</sup>Sun Yat-sen University &nbsp;&nbsp;
  <sup>2</sup>Guangdong Provincial Key Laboratory of Information Security Technology<br/>
  <sup>3</sup>Key Laboratory of Machine Intelligence and Advanced Computing, Ministry of Education<br/>
  <sub><sup>&dagger;</sup>Corresponding author &nbsp;&middot;&nbsp; <code>{qiuwlin5, caoky3}@mail2.sysu.edu.cn</code>, <code>majh8@mail.sysu.edu.cn</code></sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.26227"><img src="https://img.shields.io/badge/arXiv-2612.26227-b31b1b.svg?style=flat-square" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2612.26227"><img src="https://img.shields.io/badge/Paper-PDF-red.svg?style=flat-square" alt="Paper PDF"></a>
  <a href="https://neurips.cc/"><img src="https://img.shields.io/badge/Conference-NeurIPS%202026-4b44ce.svg?style=flat-square" alt="NeurIPS 2026"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-1.11%2B-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/QiuWilliam/ST-AWF/stargazers"><img src="https://img.shields.io/github/stars/QiuWilliam/ST-AWF?style=flat-square&color=f5b800" alt="GitHub Stars"></a>
</p>

<p>
  <a href="#-overview">Overview</a> &nbsp;&bull;&nbsp;
  <a href="#-framework">Framework</a> &nbsp;&bull;&nbsp;
  <a href="#-main-results">Main Results</a> &nbsp;&bull;&nbsp;
  <a href="#-visualizations">Visualizations</a> &nbsp;&bull;&nbsp;
  <a href="#-getting-started">Getting Started</a> &nbsp;&bull;&nbsp;
  <a href="#-citation">Citation</a>
</p>

</div>

---

## 🔥 News

- **[2026.12]** 📄 Our paper is now available on [arXiv (2612.26227)](https://arxiv.org/abs/2612.26227), and the official implementation is publicly released!
- **[2026]** 🎉 **ST-AWF** has been accepted at **NeurIPS 2026**!

---

## ✨ Overview

> **TL;DR:** Generic LLM-generated action descriptions are often coarse and noisy for specific video instances. **ST-AWF** decouples action knowledge into fine-grained **spatial** (objects/scenes) and **temporal** (sequential sub-actions) attributes, dynamically re-weights them per video via **vision-guided Top-$K$ frame similarity**, and aligns them through **dual-attention cross-modal fusion** — achieving state-of-the-art performance across base-to-novel, few-shot, and zero-shot video recognition with only **5.3M** trainable parameters on frozen CLIP ViT-B/16.

<div align="center">
  <img src="assets/motivation.png" alt="Motivation of ST-AWF" width="92%">
  <p><em><strong>Motivation.</strong> (a) Unprocessed generic LLM descriptions introduce irrelevant or absent details, causing semantic misalignment. (b) ST-AWF generates decoupled spatial and temporal attributes and adaptively weights them based on visual cues for accurate video-text alignment.</em></p>
</div>

### Key Contributions

1. **Spatial-Temporal Attributes Enhanced Prompting:** Decouples class-level LLM descriptions into offline-generated **spatial attributes** (key objects, tools, scenes) and **temporal attributes** (ordered sub-action phases), embedded alongside learnable soft context tokens into structured text prompts:
   $$P_T = [T_a][A_1]\dots[A_N][T_b][B_1]\dots[B_N][T_c][\text{CLS}]$$
2. **Vision-Guided Prompt Weighting:** Computes frame-to-attribute cosine similarities and applies a **Top-$K$ frame filtering** strategy to emphasize discriminative attributes relevant to each specific video while suppressing redundant or absent LLM attributes.
3. **Dual-Attention Cross-Modal Fusion:** Employs bidirectional cross-attention across dedicated spatial and temporal branches (augmented with lightweight temporal modeling) to refine video representations while keeping the pre-trained CLIP backbone frozen.

---

## 🏗️ Framework

<div align="center">
  <img src="assets/framework.png" alt="Overall Framework of ST-AWF" width="96%">
  <p><em><strong>Overall architecture of ST-AWF.</strong> Decoupled spatial and temporal attributes are embedded into the text prompt, dynamically aggregated into key prompts via Vision-guided Prompt Weighting, and aligned with video representations through Dual-attention Cross-modal Fusion.</em></p>
</div>

---

## 📊 Main Results

All main experiments use a frozen **CLIP ViT-B/16** backbone with only **5.3M** trainable parameters. Best results are highlighted in **bold** and second-best are <u>underlined</u>.

### 1. Base-to-Novel Generalization

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Trainable<br/>Params (M)</th>
      <th colspan="3" align="center">HMDB-51</th>
      <th colspan="3" align="center">UCF-101</th>
      <th colspan="3" align="center">SSv2</th>
      <th colspan="3" align="center">Kinetics-400</th>
    </tr>
    <tr>
      <th align="center">Base</th><th align="center">Novel</th><th align="center">HM</th>
      <th align="center">Base</th><th align="center">Novel</th><th align="center">HM</th>
      <th align="center">Base</th><th align="center">Novel</th><th align="center">HM</th>
      <th align="center">Base</th><th align="center">Novel</th><th align="center">HM</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Vanilla CLIP</td><td align="center">-</td>
      <td align="center">53.3</td><td align="center">46.8</td><td align="center">49.8</td>
      <td align="center">78.5</td><td align="center">63.6</td><td align="center">70.3</td>
      <td align="center">4.9</td><td align="center">5.3</td><td align="center">5.1</td>
      <td align="center">62.3</td><td align="center">53.4</td><td align="center">57.5</td>
    </tr>
    <tr>
      <td>ActionCLIP</td><td align="center">168.5</td>
      <td align="center">69.1</td><td align="center">37.3</td><td align="center">48.4</td>
      <td align="center">90.1</td><td align="center">58.1</td><td align="center">70.6</td>
      <td align="center">13.3</td><td align="center">10.1</td><td align="center">11.5</td>
      <td align="center">61.0</td><td align="center">46.2</td><td align="center">52.6</td>
    </tr>
    <tr>
      <td>X-CLIP</td><td align="center">131.5</td>
      <td align="center">69.4</td><td align="center">45.5</td><td align="center">55.0</td>
      <td align="center">89.9</td><td align="center">58.9</td><td align="center">71.2</td>
      <td align="center">8.5</td><td align="center">6.6</td><td align="center">7.4</td>
      <td align="center">74.1</td><td align="center">56.4</td><td align="center">64.0</td>
    </tr>
    <tr>
      <td>PromptCLIP</td><td align="center">5.0</td>
      <td align="center">46.2</td><td align="center">16.0</td><td align="center">23.8</td>
      <td align="center">90.5</td><td align="center">40.4</td><td align="center">55.9</td>
      <td align="center">8.3</td><td align="center">5.3</td><td align="center">6.5</td>
      <td align="center">69.7</td><td align="center">37.6</td><td align="center">48.8</td>
    </tr>
    <tr>
      <td>ViFi-CLIP</td><td align="center">124.7</td>
      <td align="center">73.8</td><td align="center">53.3</td><td align="center">61.9</td>
      <td align="center">92.9</td><td align="center">67.7</td><td align="center">78.3</td>
      <td align="center">16.2</td><td align="center">12.1</td><td align="center">13.9</td>
      <td align="center">76.4</td><td align="center">61.1</td><td align="center">67.9</td>
    </tr>
    <tr>
      <td>ViLT-CLIP</td><td align="center">4.5</td>
      <td align="center"><u>76.7</u></td><td align="center"><u>57.5</u></td><td align="center"><u>65.7</u></td>
      <td align="center">95.2</td><td align="center">70.5</td><td align="center">81.0</td>
      <td align="center">17.3</td><td align="center">12.8</td><td align="center">14.7</td>
      <td align="center">77.4</td><td align="center">63.0</td><td align="center">69.5</td>
    </tr>
    <tr>
      <td>OST</td><td align="center">149.6</td>
      <td align="center">75.1</td><td align="center">34.4</td><td align="center">47.2</td>
      <td align="center"><strong>96.1</strong></td><td align="center">68.9</td><td align="center">80.3</td>
      <td align="center">15.3</td><td align="center">11.5</td><td align="center">13.1</td>
      <td align="center">75.4</td><td align="center">59.6</td><td align="center">66.6</td>
    </tr>
    <tr>
      <td>MSTA<sup>&dagger;</sup></td><td align="center">8.7</td>
      <td align="center">75.7</td><td align="center">51.0</td><td align="center">60.9</td>
      <td align="center">95.4</td><td align="center">64.9</td><td align="center">77.3</td>
      <td align="center">17.4</td><td align="center">5.8</td><td align="center">8.7</td>
      <td align="center">77.4</td><td align="center">59.1</td><td align="center">67.0</td>
    </tr>
    <tr>
      <td>VTD-CLIP</td><td align="center">3.5</td>
      <td align="center">73.1</td><td align="center">47.1</td><td align="center">57.3</td>
      <td align="center">95.5</td><td align="center"><u>73.7</u></td><td align="center"><u>83.2</u></td>
      <td align="center"><u>17.8</u></td><td align="center"><u>13.9</u></td><td align="center"><u>15.4</u></td>
      <td align="center"><strong>78.5</strong></td><td align="center"><u>63.5</u></td><td align="center"><u>70.1</u></td>
    </tr>
    <tr>
      <td><strong>ST-AWF (Ours)</strong></td><td align="center"><strong>5.3</strong></td>
      <td align="center"><strong>76.9</strong></td><td align="center"><strong>58.5</strong></td><td align="center"><strong>66.5</strong></td>
      <td align="center"><u>95.7</u></td><td align="center"><strong>75.5</strong></td><td align="center"><strong>84.5</strong></td>
      <td align="center"><strong>18.5</strong></td><td align="center"><strong>14.1</strong></td><td align="center"><strong>16.0</strong></td>
      <td align="center"><u>77.9</u></td><td align="center"><strong>64.0</strong></td><td align="center"><strong>70.3</strong></td>
    </tr>
  </tbody>
</table>

### 2. Zero-Shot Video Recognition (Kinetics-400 &rarr; Downstream)

| Method | HMDB-51 | UCF-101 | Kinetics-600 |
| :--- | :---: | :---: | :---: |
| Vanilla CLIP | 40.8 &plusmn; 0.3 | 63.2 &plusmn; 0.2 | 59.8 &plusmn; 0.3 |
| ActionCLIP | 40.8 &plusmn; 5.4 | 58.3 &plusmn; 3.4 | 66.7 &plusmn; 1.1 |
| X-CLIP | 44.6 &plusmn; 5.2 | 72.0 &plusmn; 2.3 | 65.2 &plusmn; 0.4 |
| Vita-CLIP | <u>48.6 &plusmn; 0.6</u> | <u>75.0 &plusmn; 0.6</u> | 67.4 &plusmn; 0.5 |
| ViLT-CLIP | 45.3 &plusmn; 0.9 | 73.6 &plusmn; 1.1 | - |
| MSTA<sup>&dagger;</sup> | 45.8 &plusmn; 0.6 | 72.1 &plusmn; 1.0 | <u>67.8 &plusmn; 0.4</u> |
| **ST-AWF (Ours)** | **49.3 &plusmn; 1.0** | **76.3 &plusmn; 0.5** | **69.0 &plusmn; 0.3** |

### 3. Few-Shot Video Recognition ($K \in \{2, 4, 8, 16\}$)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Trainable<br/>Params (M)</th>
      <th colspan="4" align="center">HMDB-51</th>
      <th colspan="4" align="center">UCF-101</th>
      <th colspan="4" align="center">SSv2</th>
    </tr>
    <tr>
      <th align="center">K=2</th><th align="center">K=4</th><th align="center">K=8</th><th align="center">K=16</th>
      <th align="center">K=2</th><th align="center">K=4</th><th align="center">K=8</th><th align="center">K=16</th>
      <th align="center">K=2</th><th align="center">K=4</th><th align="center">K=8</th><th align="center">K=16</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Vanilla CLIP</td><td align="center">-</td>
      <td align="center">41.9</td><td align="center">41.9</td><td align="center">41.9</td><td align="center">41.9</td>
      <td align="center">63.6</td><td align="center">63.6</td><td align="center">63.6</td><td align="center">63.6</td>
      <td align="center">2.7</td><td align="center">2.7</td><td align="center">2.7</td><td align="center">2.7</td>
    </tr>
    <tr>
      <td>ActionCLIP</td><td align="center">168.5</td>
      <td align="center">47.5</td><td align="center">57.9</td><td align="center">57.3</td><td align="center">59.1</td>
      <td align="center">70.6</td><td align="center">71.5</td><td align="center">73.0</td><td align="center">91.4</td>
      <td align="center">4.1</td><td align="center">5.8</td><td align="center">8.4</td><td align="center">11.1</td>
    </tr>
    <tr>
      <td>X-CLIP</td><td align="center">131.5</td>
      <td align="center">53.0</td><td align="center">57.3</td><td align="center">62.8</td><td align="center">64.0</td>
      <td align="center">48.5</td><td align="center">75.6</td><td align="center">83.7</td><td align="center">91.4</td>
      <td align="center">3.9</td><td align="center">4.5</td><td align="center">6.8</td><td align="center">10.0</td>
    </tr>
    <tr>
      <td>PromptCLIP</td><td align="center">5.0</td>
      <td align="center">39.7</td><td align="center">50.7</td><td align="center">56.0</td><td align="center">62.4</td>
      <td align="center">71.4</td><td align="center">79.9</td><td align="center">85.7</td><td align="center">89.9</td>
      <td align="center">4.4</td><td align="center">5.1</td><td align="center">6.1</td><td align="center">9.7</td>
    </tr>
    <tr>
      <td>ViFi-CLIP</td><td align="center">124.7</td>
      <td align="center">57.2</td><td align="center">62.7</td><td align="center">64.5</td><td align="center">66.8</td>
      <td align="center">80.7</td><td align="center">85.1</td><td align="center">90.0</td><td align="center">92.7</td>
      <td align="center">6.2</td><td align="center">7.4</td><td align="center">8.5</td><td align="center"><strong>12.4</strong></td>
    </tr>
    <tr>
      <td>OST</td><td align="center">149.6</td>
      <td align="center"><u>59.1</u></td><td align="center"><u>62.9</u></td><td align="center">64.9</td><td align="center"><u>68.2</u></td>
      <td align="center"><u>82.5</u></td><td align="center"><u>87.5</u></td><td align="center"><u>91.7</u></td><td align="center"><strong>93.9</strong></td>
      <td align="center"><u>7.0</u></td><td align="center">7.7</td><td align="center"><u>8.9</u></td><td align="center"><u>12.2</u></td>
    </tr>
    <tr>
      <td>MSTA<sup>&dagger;</sup></td><td align="center">8.7</td>
      <td align="center">56.8</td><td align="center">59.8</td><td align="center"><u>65.0</u></td><td align="center">66.8</td>
      <td align="center">82.1</td><td align="center"><u>87.5</u></td><td align="center">90.8</td><td align="center"><u>93.6</u></td>
      <td align="center">6.6</td><td align="center">7.5</td><td align="center">8.8</td><td align="center">11.8</td>
    </tr>
    <tr>
      <td>VTD-CLIP</td><td align="center">3.5</td>
      <td align="center">54.0</td><td align="center">59.3</td><td align="center">64.3</td><td align="center">67.7</td>
      <td align="center">80.7</td><td align="center">86.5</td><td align="center">91.3</td><td align="center">92.6</td>
      <td align="center">5.1</td><td align="center"><u>7.8</u></td><td align="center">8.4</td><td align="center">12.0</td>
    </tr>
    <tr>
      <td><strong>ST-AWF (Ours)</strong></td><td align="center"><strong>5.3</strong></td>
      <td align="center"><strong>60.1</strong></td><td align="center"><strong>63.3</strong></td><td align="center"><strong>65.7</strong></td><td align="center"><strong>68.3</strong></td>
      <td align="center"><strong>83.6</strong></td><td align="center"><strong>88.7</strong></td><td align="center"><strong>92.2</strong></td><td align="center">93.5</td>
      <td align="center"><strong>7.1</strong></td><td align="center"><strong>8.0</strong></td><td align="center"><strong>9.2</strong></td><td align="center"><strong>12.4</strong></td>
    </tr>
  </tbody>
</table>

<details>
<summary><strong>📈 Click to view Ablation Studies, ViT-L/14 Scaling &amp; Video-Text Retrieval Results</strong></summary>

#### Component Ablation (Averaged on HMDB-51 & UCF-101 Base-to-Novel)

| Spatial-Temporal Attributes | Dual-Attention Fusion | Vision-Guided Weighting | Base | Novel | HM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| &#10007; | &#10007; | &#10007; | 82.7 | 56.8 | 67.3 |
| &#10003; | &#10007; | &#10007; | 84.3 | 64.6 | 73.2 |
| &#10003; | &#10003; | &#10007; | 85.1 | 65.2 | 73.9 |
| &#10003; | &#10003; | &#10003; | **86.3** | **67.0** | **75.4** |

#### Scaling to Larger Backbone (CLIP ViT-L/14 on UCF-101 Base-to-Novel) &amp; Video-Text Retrieval (MSR-VTT 9K)

| Task | Method | Metric 1 | Metric 2 | Metric 3 |
| :--- | :--- | :---: | :---: | :---: |
| UCF-101 Base-to-Novel (ViT-L/14) | MSTA | Base: 95.6 | Novel: 76.8 | HM: 85.2 |
| UCF-101 Base-to-Novel (ViT-L/14) | **ST-AWF (Ours)** | **Base: 96.0** | **Novel: 79.2** | **HM: 86.8** |
| MSR-VTT 9K Retrieval | ViFi-CLIP | R@1: 44.8 | R@5: 72.4 | - |
| MSR-VTT 9K Retrieval | **ST-AWF (Ours)** | **R@1: 46.2** | **R@5: 76.1** | - |

</details>

---

## 🔍 Visualizations

### Dynamic Attribute Weighting Across Frames

<table>
  <tr>
    <td align="center" width="48%">
      <img src="assets/weight_archery.png" alt="Attribute weighting for Archery" width="100%"><br/>
      <em>(a) Archery &mdash; Spatial attributes (<code>Bow</code>, <code>Arrow</code>, <code>Target</code>)</em>
    </td>
    <td align="center" width="52%">
      <img src="assets/weight_gymnastics.png" alt="Attribute weighting for Floor Gymnastics" width="100%"><br/>
      <em>(b) Floor Gymnastics &mdash; Temporal attributes (<code>Warm-up</code>, <code>Stretching</code>, <code>Tumbling passes</code>)</em>
    </td>
  </tr>
</table>

### Attention Map Comparison (ViFi-CLIP vs. ST-AWF)

<div align="center">
  <img src="assets/attention_maps.jpg" alt="Qualitative comparison of attention maps between ViFi-CLIP and ST-AWF" width="96%">
  <p><em>Compared with baseline ViFi-CLIP, ST-AWF produces sharper and semantically focused attention on hand-object interactions in <strong>Mixing</strong> and mouth movements in <strong>Chew</strong>.</em></p>
</div>

---

## 🚀 Getting Started

### Repository Structure

```text
ST-AWF/
├── assets/                 # Figures used in documentation
├── clip/                   # CLIP backbone & attribute-enhanced transformer blocks
├── configs/                # YAML configs for zero-shot, few-shot, and base-to-novel
│   ├── base2novel/
│   ├── few_shot/
│   └── zero_shot/
├── datasets/               # Video dataset loaders, augmentations, and pipelines
├── datasets_splits/        # Train/val split files for K400, K600, UCF-101, HMDB-51, SSv2
├── labels/                 # Class label CSV files for all benchmarks
├── trainers/               # ST-AWF trainer (VLPromptLearner, Static/DynamicAttributeFusion)
├── utils/                  # Config parser, optimizer, scheduler, logging utilities
├── main.py                 # Distributed training & evaluation entry point
└── requirements.txt        # Python dependencies
```

### 1. Installation

```bash
git clone https://github.com/QiuWilliam/ST-AWF.git
cd ST-AWF

conda create -n stawf python=3.8 -y
conda activate stawf
pip install -r requirements.txt
```

### 2. Data Preparation

We evaluate ST-AWF on five standard benchmarks: **Kinetics-400**, **Kinetics-600**, **UCF-101**, **HMDB-51**, and **Something-Something v2 (SSv2)**.

Update `DATA.ROOT` in your target config file under `configs/` (or override it via `--opts DATA.ROOT /path/to/dataset`):

```yaml
DATA:
  ROOT: '/path/to/dataset/<dataset_name>'
```

Ensure that the video paths match the split lists in `datasets_splits/` and label files in `labels/`.

### 3. Spatial-Temporal Attribute Preparation

Spatial and temporal attributes are generated **once offline** per dataset using an LLM (e.g., GPT-5, Qwen3.5, or Llama 4) and cached as JSON files mapping each action class name to a list of concise attribute phrases:

```json
{
  "brush hair": ["hairbrush", "hair", "hand"],
  "cartwheel": ["body", "arms", "legs"]
}
```

<details>
<summary><strong>💬 Click to view the LLM Prompt Templates used in the paper</strong></summary>

- **Spatial Prompt:**
  > `Please provide N concise spatial attributes for the action: {cls}. Each attribute should be a short phrase focusing on key objects or scenes.`
- **Temporal Prompt:**
  > `Please decompose the action: {cls} into N sequential steps. Each step should be expressed as a brief phrase capturing the core motion.`

</details>

Point `spatial_json_path` and `temporal_json_path` in [`trainers/awfclip.py`](trainers/awfclip.py) to your generated attribute JSON files before training.

### 4. Training & Evaluation

#### Zero-Shot Recognition

```bash
# Train on Kinetics-400
torchrun --nproc_per_node <num_gpus> main.py \
  --config configs/zero_shot/train/k400/16_16_vifi_clip.yaml \
  --output exp/zero_shot_k400

# Zero-shot evaluation on HMDB-51 / UCF-101 / Kinetics-600
torchrun --nproc_per_node <num_gpus> main.py \
  --config configs/zero_shot/eval/hmdb/16_32_vifi_clip_zs_hmdb51_split1.yaml \
  --resume exp/zero_shot_k400/best.pth \
  --only_test
```

#### Base-to-Novel Generalization

```bash
# Train on Base classes (e.g., Kinetics-400 split 1)
torchrun --nproc_per_node <num_gpus> main.py \
  --config configs/base2novel/prompting_base2novel/k400/16_32_vifi_clip_s1.yaml \
  --output exp/b2n_k400_s1

# Evaluate on Novel classes
torchrun --nproc_per_node <num_gpus> main.py \
  --config configs/base2novel/prompting_base2novel/k400/16_32_vifi_clip_novel_eval.yaml \
  --resume exp/b2n_k400_s1/best.pth \
  --only_test
```

#### Few-Shot Recognition

```bash
# Train 16-shot on HMDB-51 (swap 16_shot -> 2_shot / 4_shot / 8_shot)
torchrun --nproc_per_node <num_gpus> main.py \
  --config configs/few_shot/prompting_few_shot/hmdb51/16_32_prompting_16_shot.yaml \
  --output exp/few_shot_hmdb51_16shot
```

> **Tip:** You can override any YAML option directly from the command line using `--opts KEY VALUE` (e.g., `--opts DATA.ROOT /data/k400`), or adjust `--batch-size` and `--accumulation-steps` to fit your GPU memory.

---

## 📝 Citation

If you find **ST-AWF** useful in your research, please consider giving us a star ⭐ and citing our paper:

```bibtex
@inproceedings{qiu2026stawf,
  title     = {Spatial-temporal Attributes Enhanced Prompt Weighting and Fusion for Video Recognition},
  author    = {Qiu, Weilin and Cao, Kaiyan and Ma, Andy Jin-Hua},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2612.26227},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

---

## 🙏 Acknowledgements

Our codebase builds upon [CLIP](https://github.com/openai/CLIP) and [ViFi-CLIP](https://github.com/muzairkhattak/ViFi-CLIP), and draws inspiration from attribute-anchored prompt learning (**ATPrompt**, ICCV 2025). We sincerely thank the authors for open-sourcing their work.

This work was supported in part by the National Natural Science Foundation of China (U22A2095, 62276281) and the Guangdong Basic and Applied Basic Research Foundation, China (2024A1515011882).
