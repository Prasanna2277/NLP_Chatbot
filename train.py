"""
train.py — Training loop for all three chatbot architectures
  - Seq2Seq (LSTM)
  - Seq2Seq + Attention
  - Mini-GPT (Transformer)

Supports CSV files with auto column detection.
Common accepted column name pairs:
  input / response
  question / answer
  human / assistant
  user / bot
  context / reply
  src / tgt
  source / target
  prompt / completion

Chatbot from Scratch | Training Pipeline
"""

import os
import time
import math
import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from tokenizer import WordTokenizer
from model import build_seq2seq, build_seq2seq_attn, build_transformer


# ─────────────────────────────────────────────
# CSV loader — auto-detects column names
# ─────────────────────────────────────────────

# All recognised aliases, in priority order.
# First match in the CSV header wins.
INPUT_ALIASES  = ["input", "question", "human", "user",
                  "context", "src", "source", "prompt"]
OUTPUT_ALIASES = ["response", "answer", "assistant", "bot",
                  "reply", "tgt", "target", "completion"]


def load_csv_pairs(filepath: str) -> tuple[list[str], list[str]]:
    """
    Read a CSV and return (input_sentences, output_sentences).

    Tries to auto-detect which columns are the input and output sides.
    Raises a clear error if it can't find matching columns.
    """
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{filepath}' has no header row.")

        # Normalise header names for matching (lowercase, strip whitespace)
        headers      = [h.strip() for h in reader.fieldnames]
        headers_low  = [h.lower() for h in headers]

        # Map normalised name → original header
        norm_to_orig = dict(zip(headers_low, headers))

        # Find input column
        src_col = None
        for alias in INPUT_ALIASES:
            if alias in headers_low:
                src_col = norm_to_orig[alias]
                break

        # Find output column
        tgt_col = None
        for alias in OUTPUT_ALIASES:
            if alias in headers_low:
                tgt_col = norm_to_orig[alias]
                break

        # Fallback: if CSV has exactly 2 columns, use them in order
        if src_col is None and tgt_col is None and len(headers) == 2:
            src_col, tgt_col = headers[0], headers[1]
            print(f"  ⚠  No recognised column names. "
                  f"Using columns by position: '{src_col}' → '{tgt_col}'")

        if src_col is None or tgt_col is None:
            raise ValueError(
                f"Could not find input/output columns in CSV.\n"
                f"  Found columns : {headers}\n"
                f"  Expected input  column named one of: {INPUT_ALIASES}\n"
                f"  Expected output column named one of: {OUTPUT_ALIASES}\n"
                f"  Fix: rename your columns to 'input' and 'response'."
            )

        print(f"CSV columns detected → input: '{src_col}'  |  output: '{tgt_col}'")

        inputs, outputs = [], []
        for i, row in enumerate(reader, start=2):           # start=2 (row 1 = header)
            src = str(row.get(src_col, "") or "").strip()
            tgt = str(row.get(tgt_col, "") or "").strip()
            if not src or not tgt:
                continue                                     # skip empty rows silently
            inputs.append(src)
            outputs.append(tgt)

    if not inputs:
        raise ValueError(
            f"No valid rows found in '{filepath}'. "
            "Check that the file is not empty and uses UTF-8 encoding."
        )

    print(f"Loaded {len(inputs)} conversation pairs from CSV")
    return inputs, outputs


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class ConversationDataset(Dataset):
    """
    Loads input/output conversation pairs from a CSV file.

    Accepted CSV formats (column names are case-insensitive):
        input, response
        question, answer
        human, assistant
        user, bot
        context, reply
        prompt, completion
        src, tgt  /  source, target

    Two-column CSVs with no recognised names are loaded in column order.
    """

    def __init__(self, filepath: str, tokenizer: WordTokenizer,
                 max_len: int = 50,
                 input_col: str | None = None,
                 output_col: str | None = None):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.pairs: list[tuple[list[int], list[int]]] = []
        self._load(filepath, input_col, output_col)

    def _pad(self, ids: list[int]) -> list[int]:
        ids = ids[: self.max_len]
        return ids + [0] * (self.max_len - len(ids))

    def _load(self, filepath: str,
              input_col: str | None,
              output_col: str | None) -> None:

        # Allow manual override of column names
        if input_col and output_col:
            with open(filepath, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            inputs  = [str(r.get(input_col,  "") or "").strip() for r in rows]
            outputs = [str(r.get(output_col, "") or "").strip() for r in rows]
            inputs, outputs = zip(*[(i, o) for i, o in zip(inputs, outputs) if i and o])
            inputs, outputs = list(inputs), list(outputs)
            print(f"Loaded {len(inputs)} pairs (manual columns: "
                  f"'{input_col}' → '{output_col}')")
        else:
            inputs, outputs = load_csv_pairs(filepath)

        for src_text, tgt_text in zip(inputs, outputs):
            src = self._pad(self.tokenizer.encode(src_text))
            tgt = self._pad(self.tokenizer.encode(tgt_text))
            self.pairs.append((src, tgt))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        src, tgt = self.pairs[idx]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


# ─────────────────────────────────────────────
# GPT-style Language Modeling Dataset
# ─────────────────────────────────────────────

class LMDataset(Dataset):
    """
    For the Mini-GPT transformer: treat the whole corpus as one long
    token sequence and train on sliding context windows.
    """

    def __init__(self, token_ids: list[int], block_size: int = 128):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int):
        chunk = self.data[idx: idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]   # input, target (shifted by 1)


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def compute_perplexity(loss: float) -> float:
    return math.exp(loss)


# ─────────────────────────────────────────────
# Seq2Seq Training
# ─────────────────────────────────────────────

def train_seq2seq(
    model,
    loader: DataLoader,
    optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    teacher_forcing_ratio: float = 0.5,
    clip: float = 1.0,
    use_attention: bool = False,
) -> float:
    model.train()
    total_loss = 0.0

    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad()

        if use_attention:
            output, _ = model(src, tgt, teacher_forcing_ratio)
        else:
            output = model(src, tgt, teacher_forcing_ratio)

        # output: (batch, tgt_len-1, vocab_size)
        # tgt   : (batch, tgt_len)  — shift to match
        output_flat = output.reshape(-1, output.size(-1))  # (batch*(tgt_len-1), vocab)
        target_flat = tgt[:, 1:].reshape(-1)               # (batch*(tgt_len-1),)

        loss = criterion(output_flat, target_flat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def eval_seq2seq(
    model,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    use_attention: bool = False,
) -> float:
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            if use_attention:
                output, _ = model(src, tgt, teacher_forcing_ratio=0.0)
            else:
                output = model(src, tgt, teacher_forcing_ratio=0.0)
            output_flat = output.reshape(-1, output.size(-1))
            target_flat = tgt[:, 1:].reshape(-1)
            total_loss += criterion(output_flat, target_flat).item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# Transformer Training
# ─────────────────────────────────────────────

def train_transformer_epoch(
    model,
    loader: DataLoader,
    optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        logits = model(x)                                  # (batch, seq, vocab)
        loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# Main training driver
# ─────────────────────────────────────────────

def main():
    # ── Config ────────────────────────────────
    MODE = "transformer"     # "seq2seq" | "attention" | "transformer"
    DATA_PATH = "data/conversations.csv"
    CHECKPOINT_DIR = "checkpoints"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    EPOCHS = 20
    BATCH_SIZE = 32
    EMBED_DIM = 256
    HIDDEN_SIZE = 512
    NUM_LAYERS = 2
    LR = 3e-4
    MAX_LEN = 50
    VOCAB_SIZE = 5000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Tokenizer ──────────────────────────────
    tokenizer = WordTokenizer(max_vocab_size=VOCAB_SIZE)

    # Build vocab from CSV question + answer only
    inputs, outputs = load_csv_pairs(DATA_PATH)

    all_lines = inputs + outputs

    tokenizer.build_vocab(all_lines)
    tokenizer.save(os.path.join(CHECKPOINT_DIR, "vocab.json"))

    vocab_size = tokenizer.vocab_size()
    print(f"Vocab size: {vocab_size}")

    # ── Data ───────────────────────────────────
    if MODE == "transformer":

        # Flatten only conversation text into token stream
        all_ids = []

        for q, a in zip(inputs, outputs):
            all_ids.extend(tokenizer.encode(q, add_special=True))
            all_ids.extend(tokenizer.encode(a, add_special=True))

        dataset = LMDataset(all_ids, block_size=MAX_LEN)

    else:

        dataset = ConversationDataset(
            DATA_PATH,
            tokenizer,
            max_len=MAX_LEN,
            input_col="question",
            output_col="answer"
        )

    # 90/10 train/val split
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    # ── Model ──────────────────────────────────
    if MODE == "seq2seq":
        model = build_seq2seq(vocab_size, device, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS)
    elif MODE == "attention":
        model = build_seq2seq_attn(vocab_size, device, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS)
    else:
        model = build_transformer(vocab_size, device, d_model=EMBED_DIM, num_heads=8, num_layers=4)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {MODE} | Parameters: {total_params:,}")

    # ── Optimizer & scheduler ──────────────────
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR / 10)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore <pad>

    # ── Training loop ──────────────────────────
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        start = time.time()

        if MODE == "transformer":
            train_loss = train_transformer_epoch(
                model, train_loader, optimizer, criterion, device
            )
            val_loss = train_transformer_epoch(
                model, val_loader, optimizer, criterion, device
            )
        elif MODE == "attention":
            # Decay teacher forcing linearly from 1.0 → 0.3
            tf_ratio = max(0.3, 1.0 - (epoch - 1) * (0.7 / EPOCHS))
            train_loss = train_seq2seq(
                model, train_loader, optimizer, criterion, device,
                teacher_forcing_ratio=tf_ratio, use_attention=True
            )
            val_loss = eval_seq2seq(model, val_loader, criterion, device, use_attention=True)
        else:
            tf_ratio = max(0.3, 1.0 - (epoch - 1) * (0.7 / EPOCHS))
            train_loss = train_seq2seq(
                model, train_loader, optimizer, criterion, device,
                teacher_forcing_ratio=tf_ratio
            )
            val_loss = eval_seq2seq(model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - start

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} (ppl {compute_perplexity(train_loss):.1f}) | "
            f"Val Loss: {val_loss:.4f} (ppl {compute_perplexity(val_loss):.1f}) | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"best_{MODE}.pt")
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "vocab_size": vocab_size,
                "mode": MODE,
            }, ckpt_path)
            print(f"  ✓ Checkpoint saved → {ckpt_path}")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()