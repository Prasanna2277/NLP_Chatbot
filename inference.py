"""
inference.py — Response generation strategies
  1. Greedy decoding         (fastest, often repetitive)
  2. Beam search             (better quality, more compute)
  3. Top-k sampling          (diverse, controllable randomness)
  4. Nucleus (top-p) sampling (state-of-the-art quality)

Chatbot from Scratch | Decoding Strategies
"""

import torch
import torch.nn.functional as F
from tokenizer import WordTokenizer
from model import Seq2Seq, Seq2SeqAttention, MiniGPT


# ─────────────────────────────────────────────
# Seq2Seq Greedy Decode
# ─────────────────────────────────────────────

@torch.no_grad()
def greedy_decode_seq2seq(
    model: Seq2Seq | Seq2SeqAttention,
    src_ids: list[int],
    tokenizer: WordTokenizer,
    device: torch.device,
    max_len: int = 50,
) -> str:
    """
    Decode by always choosing the highest-probability token at each step.
    Fast but tends to produce generic, repetitive responses.
    """
    model.eval()
    src = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)

    # Encode
    use_attn = isinstance(model, Seq2SeqAttention)
    enc_out, hidden, cell = model.encoder(src)

    # Decode token by token
    token = torch.tensor([tokenizer.word2idx["<sos>"]], device=device)
    result = []

    for _ in range(max_len):
        if use_attn:
            logits, hidden, cell, _ = model.decoder(token, hidden, cell, enc_out)
        else:
            logits, hidden, cell = model.decoder(token, hidden, cell)

        pred = logits.argmax(dim=-1)
        idx = pred.item()

        if idx == tokenizer.word2idx["<eos>"]:
            break
        result.append(idx)
        token = pred

    return tokenizer.decode(result)


# ─────────────────────────────────────────────
# Seq2Seq Beam Search
# ─────────────────────────────────────────────

@torch.no_grad()
def beam_search_seq2seq(
    model: Seq2Seq | Seq2SeqAttention,
    src_ids: list[int],
    tokenizer: WordTokenizer,
    device: torch.device,
    beam_width: int = 5,
    max_len: int = 50,
    length_penalty: float = 0.7,
) -> str:
    """
    Beam search keeps the `beam_width` most probable partial sequences
    at each step, yielding higher-quality outputs than greedy decoding.

    length_penalty: values < 1.0 favour shorter sequences,
                    values > 1.0 favour longer sequences.
    """
    model.eval()
    src = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)

    use_attn = isinstance(model, Seq2SeqAttention)
    enc_out, hidden, cell = model.encoder(src)

    sos_idx = tokenizer.word2idx["<sos>"]
    eos_idx = tokenizer.word2idx["<eos>"]

    # Each beam: (score, token_ids, hidden, cell)
    beams = [(0.0, [sos_idx], hidden, cell)]
    completed = []

    for _ in range(max_len):
        candidates = []
        for score, ids, h, c in beams:
            if ids[-1] == eos_idx:
                completed.append((score, ids))
                continue

            token = torch.tensor([ids[-1]], device=device)
            if use_attn:
                logits, new_h, new_c, _ = model.decoder(token, h, c, enc_out)
            else:
                logits, new_h, new_c = model.decoder(token, h, c)

            log_probs = F.log_softmax(logits.squeeze(0), dim=-1)
            top_probs, top_ids = log_probs.topk(beam_width)

            for prob, idx in zip(top_probs.tolist(), top_ids.tolist()):
                candidates.append((
                    score + prob,
                    ids + [idx],
                    new_h, new_c
                ))

        if not candidates:
            break

        # Keep top beam_width beams, applying length penalty
        beams = sorted(
            candidates,
            key=lambda x: x[0] / (len(x[1]) ** length_penalty),
            reverse=True
        )[:beam_width]

    # Add incomplete beams to completed set
    completed += [(s, ids) for s, ids, _, _ in beams if ids[-1] != eos_idx]

    if not completed:
        return ""

    # Pick best by length-normalised score
    best_score, best_ids = max(
        completed,
        key=lambda x: x[0] / (len(x[1]) ** length_penalty)
    )

    # Strip <sos> / <eos>
    best_ids = [i for i in best_ids if i not in {sos_idx, eos_idx}]
    return tokenizer.decode(best_ids)


# ─────────────────────────────────────────────
# Transformer (GPT) Sampling
# ─────────────────────────────────────────────

@torch.no_grad()
def top_k_sample(
    model: MiniGPT,
    prompt_ids: list[int],
    tokenizer: WordTokenizer,
    device: torch.device,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
) -> str:
    """
    Top-k sampling: at each step, restrict the distribution to the k
    most probable tokens and sample from that subset.

    temperature > 1.0 → more random
    temperature < 1.0 → more conservative
    """
    model.eval()
    ids = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).to(device)

    eos_idx = tokenizer.word2idx.get("<eos>", -1)

    for _ in range(max_new_tokens):
        logits = model(ids)[:, -1, :]                # (1, vocab_size)
        logits = logits / temperature

        # Zero out all tokens outside the top-k
        if top_k > 0:
            topk_vals, _ = torch.topk(logits, top_k)
            threshold = topk_vals[:, -1].unsqueeze(-1)
            logits[logits < threshold] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)    # (1, 1)
        next_id = next_id.view(1, 1)                         # ensure shape (1, 1)

        ids = torch.cat([ids, next_id], dim=1)

        if next_id.item() == eos_idx:
            break

    generated = ids[0, len(prompt_ids):].tolist()
    return tokenizer.decode(generated)


@torch.no_grad()
def nucleus_sample(
    model: MiniGPT,
    prompt_ids: list[int],
    tokenizer: WordTokenizer,
    device: torch.device,
    max_new_tokens: int = 100,
    temperature: float = 0.9,
    top_p: float = 0.92,
) -> str:
    """
    Nucleus (top-p) sampling: keep the smallest set of tokens whose
    cumulative probability ≥ top_p. Adapts to the model's confidence.

    top_p = 0.9 → sample from the 90% probability mass
    """
    model.eval()
    ids = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).to(device)
    eos_idx = tokenizer.word2idx.get("<eos>", -1)

    for _ in range(max_new_tokens):
        logits = model(ids)[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)

        # Sort tokens by probability (descending) and find the nucleus
        sorted_probs, sorted_ids = torch.sort(probs, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)

        # Remove tokens once cumulative probability exceeds top_p
        remove = cumulative - sorted_probs > top_p
        sorted_probs[remove] = 0.0
        sorted_probs /= sorted_probs.sum()  # renormalize

        sampled_pos = torch.multinomial(sorted_probs, num_samples=1)   # (1, 1)
        next_id = sorted_ids[0, sampled_pos[0]].view(1, 1)             # (1, 1)
        ids = torch.cat([ids, next_id], dim=1)                         # (1, seq+1)

        if next_id.item() == eos_idx:
            break

    generated = ids[0, len(prompt_ids):].tolist()
    return tokenizer.decode(generated)


# ─────────────────────────────────────────────
# Convenience wrapper: load checkpoint + respond
# ─────────────────────────────────────────────

class ChatbotInference:
    """
    High-level wrapper. Load a saved checkpoint and generate responses.

    Usage:
        bot = ChatbotInference.from_checkpoint("checkpoints/best_attention.pt",
                                               "checkpoints/vocab.json")
        print(bot.respond("What is machine learning?"))
    """

    def __init__(self, model, tokenizer: WordTokenizer, mode: str,
                 device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.mode = mode
        self.device = device

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, vocab_path: str):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        tok = WordTokenizer()
        tok.load(vocab_path)

        ckpt = torch.load(checkpoint_path, map_location=device)
        mode = ckpt["mode"]
        vocab_size = ckpt["vocab_size"]

        from model import build_seq2seq, build_seq2seq_attn, build_transformer
        if mode == "seq2seq":
            model = build_seq2seq(vocab_size, device)
        elif mode == "attention":
            model = build_seq2seq_attn(vocab_size, device)
        else:
            model = build_transformer(vocab_size, device)

        model.load_state_dict(ckpt["model_state"])
        model.eval()
        print(f"Loaded {mode} checkpoint from epoch {ckpt['epoch']}")
        return cls(model, tok, mode, device)

    def respond(
        self,
        text: str,
        strategy: str = "beam",
        beam_width: int = 5,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.92,
    ) -> str:
        ids = self.tokenizer.encode(text)

        if self.mode in ("seq2seq", "attention"):
            use_attn = self.mode == "attention"
            if strategy == "greedy":
                return greedy_decode_seq2seq(
                    self.model, ids, self.tokenizer, self.device
                )
            else:
                return beam_search_seq2seq(
                    self.model, ids, self.tokenizer, self.device,
                    beam_width=beam_width
                )
        else:  # transformer
            if strategy == "top_k":
                return top_k_sample(
                    self.model, ids, self.tokenizer, self.device,
                    temperature=temperature, top_k=top_k
                )
            else:  # nucleus
                return nucleus_sample(
                    self.model, ids, self.tokenizer, self.device,
                    temperature=temperature, top_p=top_p
                )


# ─────────────────────────────────────────────
# Smoke-test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from model import build_seq2seq, build_transformer

    device = torch.device("cpu")
    VOCAB = 500

    tok = WordTokenizer(max_vocab_size=VOCAB)
    tok.build_vocab([
        "Hello how are you", "I am fine thank you",
        "What is machine learning", "Machine learning is AI",
        "How does attention work", "Attention is a mechanism",
    ])

    # Seq2Seq greedy
    seq_model = build_seq2seq(tok.vocab_size(), device,
                              embed_dim=64, hidden_size=128, num_layers=1)
    ids = tok.encode("how are you")
    print("Greedy:", greedy_decode_seq2seq(seq_model, ids, tok, device))
    print("Beam  :", beam_search_seq2seq(seq_model, ids, tok, device, beam_width=3))

    # Transformer nucleus
    gpt = build_transformer(tok.vocab_size(), device, d_model=64, num_heads=4, num_layers=2)
    print("Nucleus:", nucleus_sample(gpt, ids, tok, device, max_new_tokens=15))