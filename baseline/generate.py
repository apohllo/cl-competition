"""Small CLI for Polish text completion with any trained HuggingFace Causal LM.

Supports both one-shot generation (`--prompt "..."`) and interactive REPL mode
(omit `--prompt`). Works with local checkpoint directories or HF Hub repo IDs.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_completions(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_p: float = 0.92,
    top_k: int = 50,
    repetition_penalty: float = 1.1,
    num_samples: int = 1,
    add_bos: bool = False,
) -> tuple[list[str], float]:
    """Generate one or more continuations for `prompt` and return (completions, tok_per_sec)."""
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = inputs["input_ids"].to(device)
    prompt_len = input_ids.size(1)

    if add_bos and tokenizer.bos_token_id is not None and (prompt_len == 0 or input_ids[0, 0].item() != tokenizer.bos_token_id):
        bos = torch.tensor([[tokenizer.bos_token_id]], dtype=torch.long, device=device)
        input_ids = torch.cat([bos, input_ids], dim=1)
        prompt_len = input_ids.size(1)
    elif prompt_len == 0 and tokenizer.eos_token_id is not None:
        input_ids = torch.tensor([[tokenizer.eos_token_id]], dtype=torch.long, device=device)
        prompt_len = 1

    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": repetition_penalty,
        "num_return_sequences": num_samples if do_sample else 1,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        gen_kwargs["top_k"] = top_k

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(input_ids=input_ids, **gen_kwargs)
    elapsed = max(time.time() - t0, 1e-6)

    new_tokens = int((outputs.size(1) - prompt_len) * outputs.size(0))
    completions = [
        tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        for seq in outputs
    ]
    return completions, new_tokens / elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Polish text completions from a trained Causal LM.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Local checkpoint dir (e.g. outputs/.../best) or HF repo_id (e.g. apohllo/cl-competition-baseline-50m).",
    )
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None, help="Prompt text; omit for interactive REPL.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy decoding.")
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--add-bos", action="store_true", help="Prepend tokenizer BOS token (only if trained with BOS).")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"[generate] Loading {args.model} on {device} ({dtype})...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=dtype,
        use_kernels=False,
    ).to(device)
    model.eval()

    def run_once(prompt: str) -> None:
        completions, tok_s = generate_completions(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            num_samples=args.num_samples,
            add_bos=args.add_bos,
        )
        for idx, comp in enumerate(completions, 1):
            if len(completions) > 1:
                print(f"\n--- Sample {idx} ---")
            print(f"{prompt}{comp}")
        print(f"\n[{tok_s:.1f} tok/s]", file=sys.stderr)

    if args.prompt is not None:
        run_once(args.prompt)
        return

    print("Interactive Polish LM completion (empty line or Ctrl+D to quit):", file=sys.stderr)
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except EOFError:
            print()
            break
        if not prompt or prompt.lower() in {"exit", "quit"}:
            break
        run_once(prompt)


if __name__ == "__main__":
    main()
