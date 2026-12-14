#!/usr/bin/env python3
"""
Gradio playground for a trained checkpoint: prompt box plus temperature / top-p /
max-tokens sliders. Uses generate() from student/decode.py and streams tokens as
they're generated.

    uv run python app.py \
        --checkpoint artifacts/checkpoints/checkpoint_100000.pt \
        --vocab_json artifacts/vocab.json \
        --merges_txt artifacts/merges.txt \
        --share
"""

from __future__ import annotations

import argparse
import os

import gradio as gr
import torch

from student.decode import generate, load_model
from student.lm import TransformerLM
from student.tokenizer import Tokenizer

# set once by setup()
MODEL: TransformerLM | None = None
TOKENIZER: Tokenizer | None = None
END_ID: int | None = None


def setup(args: argparse.Namespace) -> None:
    global MODEL, TOKENIZER, END_ID
    TOKENIZER = Tokenizer.from_files(args.vocab_json, args.merges_txt, special_tokens=[args.end_token])
    END_ID = TOKENIZER.token_id(args.end_token)
    MODEL = load_model(args.checkpoint, args.device, context_length=args.context_length, num_heads=args.num_heads)
    n_params = sum(p.numel() for p in MODEL.parameters())
    print(f"Loaded {args.checkpoint}: {n_params / 1e6:.1f}M params on {args.device}")


def stream(prompt: str, max_new_tokens: int, temperature: float, top_p: float):
    """Yield the prompt plus everything generated so far, once per new token."""
    assert MODEL is not None and TOKENIZER is not None
    ids = TOKENIZER.encode(prompt)
    if not ids:
        yield ""
        return
    for token_id in generate(MODEL, ids, int(max_new_tokens), temperature, top_p, end_id=END_ID):
        if token_id == END_ID:
            break
        ids.append(token_id)
        yield TOKENIZER.decode(ids)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="TinyStories LM Playground") as demo:
        gr.Markdown(
            "# 📖 TinyStories LM Playground\n"
            "Generate text from your from-scratch Transformer LM. "
            "Lower temperature = safer/repetitive, higher = more creative."
        )
        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(
                    label="Prompt",
                    value="Once upon a time",
                    lines=3,
                    placeholder="Start a story...",
                )
                generate_btn = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                max_new_tokens = gr.Slider(16, 512, value=200, step=8, label="Max new tokens")
                temperature = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature (0 = greedy)")
                top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.05, label="Top-p (1.0 = off)")

        output = gr.Textbox(label="Generated text", lines=14)

        inputs = [prompt, max_new_tokens, temperature, top_p]
        generate_btn.click(fn=stream, inputs=inputs, outputs=output)
        prompt.submit(fn=stream, inputs=inputs, outputs=output)

        gr.Examples(
            examples=[
                ["Once upon a time, there was a little", 200, 0.8, 0.95],
                ["The dragon looked at the boy and said", 200, 0.9, 0.95],
                ["Lily found a shiny key in the garden.", 256, 0.7, 0.9],
            ],
            inputs=inputs,
        )
    return demo


def parse_args() -> argparse.Namespace:
    # defaults come from env vars, then ./model/, so it runs with no args on HF Spaces
    model_dir = os.environ.get("MODEL_DIR", "model")
    p = argparse.ArgumentParser(description="Gradio playground for a trained Transformer LM.")
    p.add_argument("--checkpoint", type=str, default=os.environ.get("MODEL_CKPT", f"{model_dir}/model.pt"))
    p.add_argument("--vocab_json", type=str, default=os.environ.get("VOCAB_JSON", f"{model_dir}/vocab.json"))
    p.add_argument("--merges_txt", type=str, default=os.environ.get("MERGES_TXT", f"{model_dir}/merges.txt"))
    p.add_argument("--end_token", type=str, default="<|endoftext|>", help="Stop token (if in vocab)")
    # checkpoints don't store the RoPE buffers, so these have to be passed (defaults match the main model)
    p.add_argument("--context_length", type=int, default=int(os.environ.get("CONTEXT_LENGTH", "256")))
    p.add_argument("--num_heads", type=int, default=int(os.environ.get("NUM_HEADS", "8")))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (0.0.0.0 for RunPod proxy)")
    p.add_argument("--port", type=int, default=7860, help="Port to serve on")
    p.add_argument("--share", action="store_true", help="Create a public gradio.live link")
    args, _ = p.parse_known_args()  # ignore extra args injected by the Spaces runtime
    return args


def main() -> None:
    args = parse_args()
    setup(args)
    demo = build_ui()

    if os.environ.get("SPACE_ID"):
        # on Spaces the platform handles host/port
        demo.queue().launch()
    else:
        demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
