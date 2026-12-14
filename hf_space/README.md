---
title: TinyStories LM Playground
emoji: 📖
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
short_description: Generate text from a from-scratch Transformer LM
---

# TinyStories LM Playground

Transformer language model written from scratch in PyTorch (byte-level BPE,
RoPE, SwiGLU, RMSNorm; no Hugging Face `transformers`) and trained on
TinyStories. Enter a prompt and set temperature, top-p and length; the text
streams in as it is sampled.
