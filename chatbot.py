"""
chatbot.py — Interactive command-line chatbot
Brings together all modules: tokenizer → model → inference

Run after training:
    python chatbot.py --checkpoint checkpoints/best_attention.pt \
                      --vocab checkpoints/vocab.json \
                      --strategy beam

Chatbot from Scratch | Final Interface
"""

import argparse
import sys
import torch

from inference import ChatbotInference


BANNER = """
╔══════════════════════════════════════════════════╗
║        Neural Network Chatbot from Scratch       ║
║        Built with PyTorch  |  Deep Learning      ║
╚══════════════════════════════════════════════════╝

Type a message and press Enter.
Commands:  !strategy <greedy|beam|top_k|nucleus>
           !temp <float>       (default 0.8)
           !topk <int>         (default 50)
           !topp <float>       (default 0.92)
           !beam <int>         (default 5)
           !quit
"""


def parse_args():
    p = argparse.ArgumentParser(description="Neural Network Chatbot")
    p.add_argument("--checkpoint", default="checkpoints/finetuned_transformer.pt",
               help="Path to model checkpoint")
    p.add_argument("--vocab", default="checkpoints/vocab.json",
                   help="Path to vocabulary JSON")
    p.add_argument("--strategy", default="beam",
                   choices=["greedy", "beam", "top_k", "nucleus"],
                   help="Decoding strategy")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--top_p", type=float, default=0.92)
    p.add_argument("--beam_width", type=int, default=5)
    return p.parse_args()


def print_response(text: str) -> None:
    print(f"\n  Bot › {text}\n")


def chat_loop(bot: ChatbotInference, args) -> None:
    strategy = args.strategy
    temperature = args.temperature
    top_k = args.top_k
    top_p = args.top_p
    beam_width = args.beam_width

    print(BANNER)
    print(f"  Model   : {bot.mode}")
    print(f"  Strategy: {strategy}")
    print(f"  Device  : {bot.device}")
    print()

    while True:
        try:
            user_input = input("  You  › ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── Commands ──────────────────────────
        if user_input.startswith("!"):
            parts = user_input[1:].split()
            cmd = parts[0].lower()

            if cmd == "quit":
                print("Goodbye!")
                break
            elif cmd == "strategy" and len(parts) > 1:
                strategy = parts[1]
                print(f"  [Strategy → {strategy}]")
            elif cmd == "temp" and len(parts) > 1:
                temperature = float(parts[1])
                print(f"  [Temperature → {temperature}]")
            elif cmd == "topk" and len(parts) > 1:
                top_k = int(parts[1])
                print(f"  [Top-k → {top_k}]")
            elif cmd == "topp" and len(parts) > 1:
                top_p = float(parts[1])
                print(f"  [Top-p → {top_p}]")
            elif cmd == "beam" and len(parts) > 1:
                beam_width = int(parts[1])
                print(f"  [Beam width → {beam_width}]")
            else:
                print(f"  [Unknown command: {cmd}]")
            continue

        # ── Generate response ─────────────────
        try:
            response = bot.respond(
                user_input,
                strategy=strategy,
                beam_width=beam_width,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            if not response:
                response = "(no response generated — try retraining with more data)"
            print_response(response)

        except Exception as e:
            print(f"  [Error: {e}]")


# ─────────────────────────────────────────────
# Demo mode: no checkpoint needed
# ─────────────────────────────────────────────

def run_demo():
    """
    Quick demo without a trained checkpoint.
    Builds a tiny random model and shows the pipeline.
    """
    import os
    from tokenizer import WordTokenizer
    from model import build_seq2seq_attn
    from inference import greedy_decode_seq2seq, beam_search_seq2seq

    print(BANNER)
    print("  ⚠  No checkpoint found — running DEMO with random weights.")
    print("     Responses will be nonsense until you train the model.\n")

    sample_corpus = [
        "Hello how are you", "I am fine thank you",
        "What is machine learning", "Machine learning is a branch of AI",
        "How does a neural network work",
        "A neural network learns patterns from data",
        "What is attention mechanism",
        "Attention allows the model to focus on important words",
        "What is a transformer", "Transformers use self attention",
        "Good morning", "Good morning how can I help you",
        "Tell me about deep learning",
        "Deep learning uses many layers to learn representations",
    ]

    tok = WordTokenizer(max_vocab_size=200)
    tok.build_vocab(sample_corpus)

    device = torch.device("cpu")
    model = build_seq2seq_attn(tok.vocab_size(), device, embed_dim=64,
                               hidden_size=128, num_layers=1)

    while True:
        try:
            user_input = input("  You  › ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input or user_input == "!quit":
            break

        ids = tok.encode(user_input)
        response = beam_search_seq2seq(model, ids, tok, device, beam_width=3)
        print_response(response or "(model needs training)")


def main():
    args = parse_args()

    if not __import__("os").path.exists(args.checkpoint):
        print(f"Checkpoint not found at '{args.checkpoint}'.")
        ans = input("Run demo mode instead? [y/N] ").strip().lower()
        if ans == "y":
            run_demo()
        else:
            print("Train a model first: python train.py")
        return

    try:
        bot = ChatbotInference.from_checkpoint(args.checkpoint, args.vocab)
        chat_loop(bot, args)
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()