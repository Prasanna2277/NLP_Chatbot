"""
tokenizer.py — Word-level tokenizer with BPE support
Chatbot from Scratch | Step 1: Text → Token IDs
"""

import re
import json
from collections import Counter, defaultdict


# ─────────────────────────────────────────────
# Word-Level Tokenizer
# ─────────────────────────────────────────────

class WordTokenizer:
    """Simple word-level tokenizer with special tokens."""

    PAD = "<pad>"  # padding
    UNK = "<unk>"  # unknown word
    SOS = "<sos>"  # start of sequence
    EOS = "<eos>"  # end of sequence

    def __init__(self, max_vocab_size: int = 10000):
        self.max_vocab_size = max_vocab_size
        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}
        self.word_freq: Counter = Counter()

        # Reserve indices for special tokens
        for i, tok in enumerate([self.PAD, self.UNK, self.SOS, self.EOS]):
            self.word2idx[tok] = i
            self.idx2word[i] = tok

    def _clean(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"([?.!,])", r" \1 ", text)
        text = re.sub(r"[^a-z0-9?.!, ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def build_vocab(self, sentences: list[str]) -> None:
        """Build vocabulary from a list of sentences."""
        for sent in sentences:
            for word in self._clean(sent).split():
                self.word_freq[word] += 1

        # Keep only the most frequent words
        most_common = self.word_freq.most_common(self.max_vocab_size - 4)
        for word, _ in most_common:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        print(f"Vocabulary built: {len(self.word2idx)} tokens")

    def encode(self, text: str, add_special: bool = True) -> list[int]:
        """Convert a sentence to a list of token IDs."""
        tokens = self._clean(text).split()
        ids = [self.word2idx.get(t, self.word2idx[self.UNK]) for t in tokens]
        if add_special:
            ids = [self.word2idx[self.SOS]] + ids + [self.word2idx[self.EOS]]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """Convert token IDs back to a string."""
        special = {self.word2idx[t] for t in [self.PAD, self.SOS, self.EOS]}
        words = []
        for i in ids:
            if skip_special and i in special:
                continue
            words.append(self.idx2word.get(i, self.UNK))
        return " ".join(words)

    def vocab_size(self) -> int:
        return len(self.word2idx)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"word2idx": self.word2idx, "idx2word": self.idx2word}, f)

    def load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        self.word2idx = data["word2idx"]
        self.idx2word = {int(k): v for k, v in data["idx2word"].items()}


# ─────────────────────────────────────────────
# Byte-Pair Encoding (BPE) Tokenizer
# ─────────────────────────────────────────────

class BPETokenizer:
    """
    Minimal Byte-Pair Encoding tokenizer.
    Handles out-of-vocabulary words by splitting into subwords.
    """

    def __init__(self, vocab_size: int = 5000, num_merges: int = 1000):
        self.vocab_size = vocab_size
        self.num_merges = num_merges
        self.merges: list[tuple] = []
        self.vocab: dict[str, int] = {}
        self.inv_vocab: dict[int, str] = {}

        # Special tokens
        for i, tok in enumerate(["<pad>", "<unk>", "<sos>", "<eos>"]):
            self.vocab[tok] = i
            self.inv_vocab[i] = tok

    def _get_word_freqs(self, corpus: list[str]) -> dict:
        """Split words into character sequences with end-of-word marker.</s>"""
        freq = defaultdict(int)
        for sentence in corpus:
            for word in sentence.lower().split():
                # Each word is represented as a tuple of chars + </w>
                freq[" ".join(list(word)) + " </w>"] += 1
        return freq

    def _get_pairs(self, word_freqs: dict) -> Counter:
        """Count frequency of every adjacent symbol pair."""
        pairs = Counter()
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def _merge_pair(self, pair: tuple, word_freqs: dict) -> dict:
        """Merge the most frequent pair across all words."""
        new_freqs = {}
        bigram = " ".join(pair)
        replacement = "".join(pair)
        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_freqs[new_word] = freq
        return new_freqs

    def train(self, corpus: list[str]) -> None:
        """Learn BPE merge rules from a text corpus."""
        word_freqs = self._get_word_freqs(corpus)

        # Seed vocab with all unique characters
        chars = set()
        for word in word_freqs:
            chars.update(word.split())
        for ch in sorted(chars):
            if ch not in self.vocab:
                idx = len(self.vocab)
                self.vocab[ch] = idx
                self.inv_vocab[idx] = ch

        print(f"Initial vocab size: {len(self.vocab)}")

        # Iteratively merge the most frequent pair
        for i in range(self.num_merges):
            if len(self.vocab) >= self.vocab_size:
                break
            pairs = self._get_pairs(word_freqs)
            if not pairs:
                break
            best = pairs.most_common(1)[0][0]
            word_freqs = self._merge_pair(best, word_freqs)
            self.merges.append(best)
            merged = "".join(best)
            if merged not in self.vocab:
                idx = len(self.vocab)
                self.vocab[merged] = idx
                self.inv_vocab[idx] = merged

        print(f"BPE vocab size after {len(self.merges)} merges: {len(self.vocab)}")

    def _tokenize_word(self, word: str) -> list[str]:
        """Apply learned merges to a single word."""
        symbols = list(word) + ["</w>"]
        symbols = [" ".join(symbols)]
        # Rebuild as list form then apply merges
        syms = list(word) + ["</w>"]
        for merge in self.merges:
            i = 0
            new_syms = []
            while i < len(syms):
                if i < len(syms) - 1 and (syms[i], syms[i + 1]) == merge:
                    new_syms.append(syms[i] + syms[i + 1])
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            syms = new_syms
        return syms

    def encode(self, text: str) -> list[int]:
        ids = [self.vocab["<sos>"]]
        for word in text.lower().split():
            for subword in self._tokenize_word(word):
                ids.append(self.vocab.get(subword, self.vocab["<unk>"]))
        ids.append(self.vocab["<eos>"])
        return ids

    def decode(self, ids: list[int]) -> str:
        tokens = [self.inv_vocab.get(i, "<unk>") for i in ids
                  if i not in {self.vocab["<pad>"], self.vocab["<sos>"], self.vocab["<eos>"]}]
        return "".join(tokens).replace("</w>", " ").strip()


# ─────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    sample = [
        "Hello how are you",
        "I am fine thank you",
        "What is machine learning",
        "Machine learning is a branch of AI",
        "How are you doing today",
    ]

    print("=" * 50)
    print("Word Tokenizer")
    print("=" * 50)
    tok = WordTokenizer(max_vocab_size=100)
    tok.build_vocab(sample)
    ids = tok.encode("What is machine learning")
    print(f"Encoded : {ids}")
    print(f"Decoded : {tok.decode(ids)}")

    print()
    print("=" * 50)
    print("BPE Tokenizer")
    print("=" * 50)
    bpe = BPETokenizer(vocab_size=200, num_merges=50)
    bpe.train(sample)
    ids = bpe.encode("machine learning")
    print(f"Encoded : {ids}")
    print(f"Decoded : {bpe.decode(ids)}")