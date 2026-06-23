"""
model.py — Neural architectures for the chatbot
  1. Seq2Seq with LSTM (Beginner)
  2. Seq2Seq with Bahdanau Attention (Intermediate)
  3. Transformer Decoder / Mini-GPT (Advanced)

Chatbot from Scratch | Steps 3–5
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════
# 1. Seq2Seq LSTM — Beginner
# ══════════════════════════════════════════════════════

class Encoder(nn.Module):
    """
    Reads the full input sentence and compresses it into
    a (hidden, cell) context vector pair.
    """

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_size: int, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor):
        # src: (batch, src_len)
        embedded = self.dropout(self.embedding(src))          # (batch, src_len, embed_dim)
        outputs, (hidden, cell) = self.lstm(embedded)         # outputs: (batch, src_len, hidden)
        return outputs, hidden, cell


class Decoder(nn.Module):
    """
    Generates the response one token at a time,
    conditioned on the encoder's context vector.
    """

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_size: int, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token: torch.Tensor,
                hidden: torch.Tensor, cell: torch.Tensor):
        # tgt_token: (batch,) — one token per step
        tgt_token = tgt_token.unsqueeze(1)                    # (batch, 1)
        embedded = self.dropout(self.embedding(tgt_token))    # (batch, 1, embed_dim)
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        logits = self.fc_out(output.squeeze(1))               # (batch, vocab_size)
        return logits, hidden, cell


class Seq2Seq(nn.Module):
    """
    Full Seq2Seq model: Encoder → context vector → Decoder.
    Uses teacher forcing during training.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                teacher_forcing_ratio: float = 0.5):
        """
        src: (batch, src_len)
        tgt: (batch, tgt_len)
        Returns: logits (batch, tgt_len-1, vocab_size)
        """
        batch_size = src.shape[0]
        tgt_len = tgt.shape[1]
        vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, tgt_len - 1, vocab_size).to(self.device)
        enc_outputs, hidden, cell = self.encoder(src)

        # First decoder input is <sos>
        input_token = tgt[:, 0]

        for t in range(tgt_len - 1):
            logits, hidden, cell = self.decoder(input_token, hidden, cell)
            outputs[:, t] = logits

            # Teacher forcing: feed the ground-truth next token with probability p
            if torch.rand(1).item() < teacher_forcing_ratio:
                input_token = tgt[:, t + 1]
            else:
                input_token = logits.argmax(dim=-1)

        return outputs


# ══════════════════════════════════════════════════════
# 2. Bahdanau Attention — Intermediate
# ══════════════════════════════════════════════════════

class BahdanauAttention(nn.Module):
    """
    Additive (Bahdanau) attention.
    At each decoder step, computes a weighted sum over all encoder states.

    score(s, h) = v · tanh(W_s · s + W_h · h)
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W_hidden = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_encoder = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, decoder_hidden: torch.Tensor,
                encoder_outputs: torch.Tensor):
        """
        decoder_hidden : (batch, hidden_size)  — top layer of decoder
        encoder_outputs: (batch, src_len, hidden_size)
        Returns:
          context : (batch, hidden_size)
          weights : (batch, src_len)  — attention probabilities
        """
        # Expand decoder hidden to match encoder sequence length
        dec = self.W_hidden(decoder_hidden).unsqueeze(1)        # (batch, 1, hidden)
        enc = self.W_encoder(encoder_outputs)                   # (batch, src_len, hidden)
        energy = self.v(torch.tanh(dec + enc)).squeeze(-1)     # (batch, src_len)
        weights = F.softmax(energy, dim=-1)                     # (batch, src_len)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class AttentionDecoder(nn.Module):
    """LSTM decoder enhanced with Bahdanau attention."""

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_size: int, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.attention = BahdanauAttention(hidden_size)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # Input = embedding + context vector concatenated
        self.lstm = nn.LSTM(
            embed_dim + hidden_size, hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.fc_out = nn.Linear(hidden_size * 2 + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token: torch.Tensor, hidden: torch.Tensor,
                cell: torch.Tensor, encoder_outputs: torch.Tensor):
        tgt_token = tgt_token.unsqueeze(1)
        embedded = self.dropout(self.embedding(tgt_token))     # (batch, 1, embed_dim)

        # Use the top decoder layer hidden state for attention
        top_hidden = hidden[-1]                                 # (batch, hidden_size)
        context, attn_weights = self.attention(top_hidden, encoder_outputs)

        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
        output, (hidden, cell) = self.lstm(rnn_input, (hidden, cell))

        # Concatenate for richer prediction
        pred_input = torch.cat([output.squeeze(1), context, embedded.squeeze(1)], dim=-1)
        logits = self.fc_out(pred_input)
        return logits, hidden, cell, attn_weights


class Seq2SeqAttention(nn.Module):
    """Seq2Seq with Bahdanau attention."""

    def __init__(self, encoder: Encoder, decoder: AttentionDecoder,
                 device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                teacher_forcing_ratio: float = 0.5):
        batch_size = src.shape[0]
        tgt_len = tgt.shape[1]
        vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, tgt_len - 1, vocab_size).to(self.device)
        attention_weights = []

        enc_outputs, hidden, cell = self.encoder(src)
        input_token = tgt[:, 0]

        for t in range(tgt_len - 1):
            logits, hidden, cell, attn = self.decoder(
                input_token, hidden, cell, enc_outputs
            )
            outputs[:, t] = logits
            attention_weights.append(attn.detach())

            if torch.rand(1).item() < teacher_forcing_ratio:
                input_token = tgt[:, t + 1]
            else:
                input_token = logits.argmax(dim=-1)

        return outputs, torch.stack(attention_weights, dim=1)


# ══════════════════════════════════════════════════════
# 3. Transformer (Mini-GPT Decoder) — Advanced
# ══════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """
    Injects position information using sine/cosine functions.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                                   # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head scaled dot-product self-attention.
    Attention(Q, K, V) = softmax(QK^T / √d_k) · V
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq, d_model) → (batch, heads, seq, d_k)"""
        batch, seq, _ = x.shape
        x = x.view(batch, seq, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        Q = self._split_heads(self.W_q(x))
        K = self._split_heads(self.W_k(x))
        V = self._split_heads(self.W_v(x))

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = self.dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(weights, V)                     # (batch, heads, seq, d_k)

        # Merge heads back
        batch, _, seq, _ = context.shape
        context = context.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        return self.W_o(context)


class FeedForward(nn.Module):
    """Position-wise feed-forward network: FFN(x) = max(0, xW1+b1)W2+b2"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    One transformer decoder block (causal / autoregressive):
      x → LayerNorm → MultiHeadSelfAttention → residual
        → LayerNorm → FeedForward → residual
    Uses pre-norm (GPT-2 style) for training stability.
    """

    def __init__(self, d_model: int, num_heads: int,
                 d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """
    Mini GPT-style transformer decoder.
    Autoregressive: each token only attends to past tokens (causal mask).

    Architecture:
        Token Embedding + Positional Encoding
             ↓
        N × TransformerBlock  (with causal self-attention)
             ↓
        LayerNorm → Linear → logits (vocab_size)
    """

    def __init__(self, vocab_size: int, d_model: int = 256, num_heads: int = 8,
                 num_layers: int = 4, d_ff: int = 1024,
                 max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.ln_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights between input embedding and output projection (common trick)
        self.head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _causal_mask(self, seq_len: int,
                     device: torch.device) -> torch.Tensor:
        """Lower-triangular mask: token i can only attend to tokens 0..i"""
        return torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        tokens: (batch, seq_len)
        Returns: logits (batch, seq_len, vocab_size)
        """
        seq_len = tokens.size(1)
        mask = self._causal_mask(seq_len, tokens.device)

        x = self.pos_enc(self.token_emb(tokens) * math.sqrt(self.d_model))

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_final(x)
        return self.head(x)


# ══════════════════════════════════════════════════════
# Factory helpers
# ══════════════════════════════════════════════════════

def build_seq2seq(vocab_size: int, device: torch.device,
                  embed_dim: int = 256, hidden_size: int = 512,
                  num_layers: int = 2) -> Seq2Seq:
    enc = Encoder(vocab_size, embed_dim, hidden_size, num_layers)
    dec = Decoder(vocab_size, embed_dim, hidden_size, num_layers)
    return Seq2Seq(enc, dec, device).to(device)


def build_seq2seq_attn(vocab_size: int, device: torch.device,
                       embed_dim: int = 256, hidden_size: int = 512,
                       num_layers: int = 2) -> Seq2SeqAttention:
    enc = Encoder(vocab_size, embed_dim, hidden_size, num_layers)
    dec = AttentionDecoder(vocab_size, embed_dim, hidden_size, num_layers)
    return Seq2SeqAttention(enc, dec, device).to(device)


def build_transformer(vocab_size: int, device: torch.device,
                      d_model: int = 256, num_heads: int = 8,
                      num_layers: int = 4) -> MiniGPT:
    return MiniGPT(vocab_size, d_model, num_heads, num_layers).to(device)


# ─────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cpu")
    VOCAB, B, S = 1000, 4, 12

    print("Seq2Seq (LSTM):")
    model = build_seq2seq(VOCAB, device)
    src = torch.randint(1, VOCAB, (B, S))
    tgt = torch.randint(1, VOCAB, (B, S))
    out = model(src, tgt)
    print(f"  output shape: {out.shape}")  # (4, 11, 1000)

    print("\nSeq2Seq + Attention:")
    model_attn = build_seq2seq_attn(VOCAB, device)
    out, attn = model_attn(src, tgt)
    print(f"  output shape: {out.shape}")
    print(f"  attention shape: {attn.shape}")

    print("\nMini-GPT (Transformer):")
    gpt = build_transformer(VOCAB, device)
    tokens = torch.randint(1, VOCAB, (B, S))
    logits = gpt(tokens)
    print(f"  logits shape: {logits.shape}")   # (4, 12, 1000)
    print(f"  parameters: {sum(p.numel() for p in gpt.parameters()):,}")