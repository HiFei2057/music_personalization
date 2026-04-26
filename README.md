# 🎵 Personalized ABC Music Generation (Device–Edge System)

A **privacy-preserving** system for personalized symbolic music generation using [ChatMusician](https://huggingface.co/m-a-p/ChatMusician-Base) (LLaMA2-7B, ABC notation) with **per-cluster PEFT LoRA adapters**, designed for edge/mobile deployment.

## 🔍 Overview

A three-tier **device–edge–model** architecture:

* The **device** encodes user listening history into a compact descriptor (no raw data leaves the device)
* The **edge server** selects the best LoRA adapter via FAISS ANN search
* The **device** generates ABC music locally using ChatMusician-Base + the selected adapter

---

## ⚙️ Key Features

* **🔐 Privacy-first design** — Only compact descriptors are transmitted; no raw listening logs, prompts, or session traces are shared.
* **🎼 ChatMusician base model** — LLaMA2-7B continually pre-trained on ABC notation; generates well-structured, full-length music from text instructions.
* **📦 Efficient personalization via PEFT LoRA** — A bank of lightweight adapters (`q_proj`, `v_proj`) captures diverse musical styles without full model duplication.
* **⚡ Edge-assisted routing** — ANN (FAISS) search + multi-objective scoring (preference similarity, footprint, style tags, resource constraints).
* **📉 Resource-aware deployment** — Adapter selection respects device memory/compute limits.

---

## 🧠 How It Works

1. **Local Representation** — The device encodes user listening history into a compact descriptor vector (key histogram + meter histogram + rhythmic bigrams).
2. **Edge Routing** — The edge server matches this descriptor against a FAISS adapter registry and returns the best adapter ID.
3. **On-Device Generation** — The selected LoRA adapter is applied to ChatMusician-Base and ABC music is generated using the ChatMusician chat template:
   ```
   Human: {instruction} </s> Assistant: {generated_abc} </s>
   ```

---

## 🗂️ Repository Structure

```
.
├── config.yaml          # All hyperparameters and paths
├── main.py              # Pipeline entry point
├── model.py             # ChatMusician model + PEFT LoRA management
├── dataset_loader.py    # Dataset loading, tokenization (ChatMusician format)
├── trainer.py           # Base model training + per-cluster LoRA fine-tuning
├── edge_routing.py      # FAISS ANN adapter routing
├── evaluation.py        # Generation quality, personalization, system metrics
├── lora_adapter.py      # Standalone LoRA adapter module (reference)
├── utils.py             # Config loading, descriptor generation, scoring
└── ChatMusician/        # ChatMusician submodule (inference demo, training scripts)
```

---

## 🛠️ Environment Setup

### Requirements (from ChatMusician)

- Python 3.8 and above
- PyTorch 2.0 and above are recommended
- CUDA 11.4 and above are recommended
- Deepspeed 0.10 and above are recommended

### Install Dependencies

```bash
pip install -r ChatMusician/requirements.txt
```

Then install the additional project dependencies:

```bash
pip install peft faiss-cpu datasets tqdm torchmetrics pyyaml scipy
```

> For GPU with FAISS support, replace `faiss-cpu` with `faiss-gpu`.

### Optional: ABC Audio Rendering

To convert generated ABC notation to audio (MIDI → audio via MuseScore):

```bash
# Ubuntu/Debian
sudo apt-get update && sudo apt-get install abcmidi

# macOS (Homebrew)
brew install abcmidi
```

Install [MuseScore](https://musescore.org/en/handbook/3/install-macos) for score rendering and audio export.

---

## 🚀 Quickstart

### 1. Configure

Edit `config.yaml` to set paths and hyperparameters. Key fields:

```yaml
data:
  model_name: "m-a-p/ChatMusician-Base"   # HuggingFace model ID
  base_model_path: "./model_checkpoints"  # Where adapters are saved
  dataset_name: "tglcourse/abc_tunes"     # ABC tunes dataset

model:
  adapter:
    rank: 16
    alpha: 16
    target_modules: [q_proj, v_proj]      # LLaMA2 attention layers
```

### 2. Run the Full Pipeline

```bash
python main.py
```

This executes the complete pipeline:
1. Load and tokenize `tglcourse/abc_tunes` with the ChatMusician tokenizer
2. Fine-tune ChatMusician-Base (global pass)
3. Fine-tune per-cluster PEFT LoRA adapters (32 clusters by default)
4. Simulate edge routing with FAISS ANN
5. Generate personalized ABC music per simulated user
6. Evaluate generation quality and system performance

### 3. Standalone ChatMusician Web Demo

To run the ChatMusician interactive demo with real-time audio rendering:

```bash
cd ChatMusician/
python model/infer/chatmusician_web_demo.py -c "m-a-p/ChatMusician" --server_port 8888
```

Example prompt:
```
Using ABC notation, recreate the given text as a musical score.
Meter C
Key D
Note Length 1/8
Rhythm reel
```

### 4. Merge a LoRA Adapter into the Base Model

After fine-tuning, you can merge a cluster adapter with the base weights:

```bash
cd ChatMusician/
python model/train/merge.py \
  --ori_model_dir m-a-p/ChatMusician-Base \
  --model_dir ./model_checkpoints/adapters/adapter_cluster_0 \
  --output_dir ./merged_model_cluster_0
```

---

## 📐 ChatMusician Instruction Format

All prompts follow the ChatMusician chat template. Training data is automatically formatted as:

```
Human: Using ABC notation, generate a complete musical score. </s> Assistant: {abc_tune} </s>
```

Loss is computed **only on the Assistant (ABC) portion** — the Human prompt tokens are masked with `-100`.

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| Perplexity | Token-level cross-entropy of generated sequences |
| Validity rate | % of outputs with valid ABC syntax |
| Key / meter alignment | Match rate against ground-truth metadata |
| Distinct-n | Unique n-gram ratio (lexical diversity) |
| Repetition rate | Fraction of repeated n-grams (≥3 occurrences) |
| Preference alignment | Likelihood gap between matched vs. mismatched cluster tunes |
| Latency / memory | End-to-end generation time and peak GPU memory |

---

## 🚀 Why This Matters

This project demonstrates that **personalized generative models can scale to real-world deployment** without sacrificing:

* User privacy
* System efficiency
* Model quality (backed by ChatMusician's pre-trained ABC competence)

Particularly suitable for mobile creative applications, on-device AI assistants, and privacy-sensitive personalization systems.

---

## 📖 Citation

If you use ChatMusician in this work, please cite:

```bibtex
@misc{yuan2024chatmusician,
      title={ChatMusician: Understanding and Generating Music Intrinsically with LLM},
      author={Ruibin Yuan and Hanfeng Lin and Yi Wang and Zeyue Tian and Shangda Wu and Tianhao Shen and Ge Zhang and Yuhang Wu and Cong Liu and Ziya Zhou and Ziyang Ma and Liumeng Xue and Ziyu Wang and Qin Liu and Tianyu Zheng and Yizhi Li and Yinghao Ma and Yiming Liang and Xiaowei Chi and Ruibo Liu and Zili Wang and Pengfei Li and Jingcheng Wu and Chenghua Lin and Qifeng Liu and Tao Jiang and Wenhao Huang and Wenhu Chen and Emmanouil Benetos and Jie Fu and Gus Xia and Roger Dannenberg and Wei Xue and Shiyin Kang and Yike Guo},
      year={2024},
      eprint={2402.16153},
      archivePrefix={arXiv},
      primaryClass={cs.SD}
}
```

---
