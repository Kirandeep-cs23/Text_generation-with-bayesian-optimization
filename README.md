# Bayesian Optimization for Transformer-based Machine Translation

**Project Overview:**  
This project demonstrates fine-tuning a Transformer-based MarianMT model (German → English) and applying **Bayesian Optimization** to tune decoding hyperparameters for text generation, improving validation BLEU score efficiently.

---

## 🛠️ Features
- Fine-tuned **MarianMT (Helsinki-NLP)** on a small De→En parallel corpus (~5k training samples).  
- Implemented **Bayesian Optimization** to automatically tune decoding hyperparameters:
  - `temperature` (controls randomness)
  - `top-k` (number of tokens to sample from)
  - `top-p` (cumulative probability for nucleus sampling)  
- Reduced hyperparameter search space from **1000+ combinations to 20 trials**.  
- Generated fluent translations with BLEU evaluation (validation BLEU: **80.34**).  

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install transformers==4.41.2 datasets==2.19.0 evaluate==0.4.1 sacrebleu==2.4.0 sentencepiece==0.2.0 accelerate==0.30.1 scikit-optimize
