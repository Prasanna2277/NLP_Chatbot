# Neural Network Chatbot from Scratch

A full NLP pipeline built in PyTorch — no APIs, no pre-trained models.

## Architecture

```
Text Input
   ↓
tokenizer.py   →  Word-level or BPE tokenizer
   ↓
model.py       →  Seq2Seq (LSTM) / + Attention / Mini-GPT (Transformer)
   ↓
train.py       →  Training loop with teacher forcing & checkpointing
   ↓
inference.py   →  Greedy / Beam search / Top-k / Nucleus sampling
   ↓
chatbot.py     →  Interactive CLI interface
```

## Setup

```bash
pip install torch numpy pandas nltk spacy tqdm matplotlib
```

## Usage

### Step 1 — Add training data
Edit `data/conversations.txt`. Each pair of lines = one conversation turn:
```
How are you?
I am fine, thank you.
```

### Step 2 — Choose your level and train

**Beginner** — LSTM Seq2Seq:
```bash
# In train.py, set MODE = "seq2seq"
python train.py
```

**Intermediate** — Seq2Seq + Bahdanau Attention:
```bash
# In train.py, set MODE = "attention"
python train.py
```

**Advanced** — Mini-GPT Transformer:
```bash
# In train.py, set MODE = "transformer"
python train.py
```

### Step 3 — Chat

```bash
# Default: attention model with beam search
python chatbot.py

# Specify checkpoint and strategy
python chatbot.py --checkpoint checkpoints/best_transformer.pt \
                  --vocab checkpoints/vocab.json \
                  --strategy nucleus

# Demo mode (no training needed, random weights)
python chatbot.py  # press y when prompted
```

### In-chat commands
| Command | Effect |
|---|---|
| `!strategy beam` | Switch decoding strategy |
| `!temp 0.9` | Set sampling temperature |
| `!topk 40` | Set top-k value |
| `!topp 0.85` | Set nucleus probability |
| `!beam 5` | Set beam width |
| `!quit` | Exit |

## File Reference

| File | Purpose |
|---|---|
| `tokenizer.py` | Word-level + BPE tokenizers |
| `model.py` | Encoder, Decoder, Attention, Transformer blocks |
| `train.py` | Training loop, dataset, checkpointing |
| `inference.py` | Greedy, beam, top-k, nucleus decoding |
| `chatbot.py` | Interactive CLI |
| `data/conversations.txt` | Training conversations |

## Key Hyperparameters (train.py)

| Parameter | Default | Notes |
|---|---|---|
| `VOCAB_SIZE` | 5000 | Increase for larger datasets |
| `EMBED_DIM` | 256 | Embedding vector size |
| `HIDDEN_SIZE` | 512 | LSTM hidden units |
| `NUM_LAYERS` | 2 | LSTM depth |
| `EPOCHS` | 20 | More = better (watch for overfitting) |
| `BATCH_SIZE` | 32 | Reduce if OOM |
| `LR` | 3e-4 | AdamW learning rate |

## Datasets to try

- **DailyDialog** — clean casual conversations (beginner)
- **Cornell Movie Dialogs** — rich, expressive language (intermediate)
- **Ubuntu Dialogue Corpus** — technical Q&A (advanced)