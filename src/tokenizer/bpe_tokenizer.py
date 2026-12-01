"""Pure-Python byte-level Byte Pair Encoding (BPE) tokenizer."""

from __future__ import annotations

import heapq
import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple


SPECIAL_TOKENS: Dict[str, int] = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|unk|>": 3,
    "<|user|>": 4,
    "<|assistant|>": 5,
}

BASE_BYTE_OFFSET: int = len(SPECIAL_TOKENS)  # 6
NUM_BASE_BYTES: int = 256
MERGE_START_ID: int = BASE_BYTE_OFFSET + NUM_BASE_BYTES  # 262

# Splits contractions, optional-space + Unicode letters (supports English & Vietnamese),
# optional-space + up to 3 digits, optional-space + punctuation/underscores, and whitespace.
DEFAULT_PRETOKENIZE_PATTERN: str = (
    r"'(?:[sdmtSDMT]|ll|LL|ve|VE|re|RE)"
    r"| ?[^\W\d_]+"
    r"| ?\d{1,3}"
    r"| ?[^\s\w]+"
    r"| ?_+"
    r"|\s+(?!\S)"
    r"|\s+"
    r"|."
)


class BytePairTokenizer:
    """Pure-Python byte-level BPE tokenizer with special token support."""

    def __init__(self, pattern: str = DEFAULT_PRETOKENIZE_PATTERN) -> None:
        self.pattern: str = pattern
        self._chunk_re = re.compile(self.pattern, re.DOTALL)

        self.special_tokens: Dict[str, int] = dict(SPECIAL_TOKENS)
        self.id_to_special: Dict[int, str] = {v: k for k, v in self.special_tokens.items()}
        self._special_re = re.compile(
            "(" + "|".join(re.escape(tok) for tok in self.special_tokens) + ")"
        )

        self.pad_token_id: int = self.special_tokens["<|pad|>"]
        self.bos_token_id: int = self.special_tokens["<|bos|>"]
        self.eos_token_id: int = self.special_tokens["<|eos|>"]
        self.unk_token_id: int = self.special_tokens["<|unk|>"]
        self.user_token_id: int = self.special_tokens["<|user|>"]
        self.assistant_token_id: int = self.special_tokens["<|assistant|>"]

        # Map (left_id, right_id) -> merged_id (monotonically increasing from 262)
        self.merges: Dict[Tuple[int, int], int] = {}
        # Ordered list of (left_id, right_id, merged_id) for serialization
        self.merge_list: List[Tuple[int, int, int]] = []
        # Map token_id -> raw bytes (for IDs >= 6)
        self.id_to_bytes: Dict[int, bytes] = {
            BASE_BYTE_OFFSET + b: bytes([b]) for b in range(NUM_BASE_BYTES)
        }
        self._encode_cache: Dict[bytes, Tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return MERGE_START_ID + len(self.merge_list)

    def __len__(self) -> int:
        return self.vocab_size

    def _pretokenize_chunks(self, text: str) -> List[str]:
        """Split text into pre-tokenized string chunks, stripping special tokens."""
        if not text:
            return []
        chunks: List[str] = []
        for segment in self._special_re.split(text):
            if not segment or segment in self.special_tokens:
                continue
            chunks.extend(self._chunk_re.findall(segment))
        return chunks

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_frequency: int = 2,
        verbose: bool = False,
    ) -> "BytePairTokenizer":
        """Train byte-level BPE merges using incremental pair counts and a max-heap."""
        if vocab_size < MERGE_START_ID:
            raise ValueError(
                f"vocab_size must be at least {MERGE_START_ID}, got {vocab_size}"
            )

        self.merges.clear()
        self.merge_list.clear()
        self.id_to_bytes = {
            BASE_BYTE_OFFSET + b: bytes([b]) for b in range(NUM_BASE_BYTES)
        }
        self._encode_cache.clear()

        word_counter: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            for chunk in self._pretokenize_chunks(text):
                raw = chunk.encode("utf-8")
                if raw:
                    word_counter[tuple(BASE_BYTE_OFFSET + b for b in raw)] += 1

        if not word_counter:
            return self

        words: List[List[int]] = []
        word_freqs: List[int] = []
        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_words: Dict[Tuple[int, int], set] = defaultdict(set)

        for idx, (word_tuple, freq) in enumerate(word_counter.items()):
            w_list = list(word_tuple)
            words.append(w_list)
            word_freqs.append(freq)
            for i in range(len(w_list) - 1):
                pair = (w_list[i], w_list[i + 1])
                pair_counts[pair] += freq
                pair_words[pair].add(idx)

        heap: List[Tuple[int, Tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
        ]
        heapq.heapify(heap)

        num_merges = vocab_size - MERGE_START_ID
        for merge_step in range(num_merges):
            best_pair: Optional[Tuple[int, int]] = None
            best_count = 0

            while heap:
                neg_cnt, cand_pair = heapq.heappop(heap)
                cur_cnt = pair_counts.get(cand_pair, 0)
                if cur_cnt == -neg_cnt and cur_cnt >= min_frequency:
                    best_pair = cand_pair
                    best_count = cur_cnt
                    break

            if best_pair is None:
                break

            new_id = MERGE_START_ID + merge_step
            self.merges[best_pair] = new_id
            self.merge_list.append((best_pair[0], best_pair[1], new_id))
            self.id_to_bytes[new_id] = (
                self.id_to_bytes[best_pair[0]] + self.id_to_bytes[best_pair[1]]
            )

            affected_indices = list(pair_words.pop(best_pair, ()))
            pair_counts[best_pair] = 0
            dirty_pairs = set()

            p0, p1 = best_pair
            for w_idx in affected_indices:
                word = words[w_idx]
                if len(word) < 2:
                    continue
                wf = word_freqs[w_idx]

                # Subtract all current pairs of this word before merging
                for i in range(len(word) - 1):
                    old_p = (word[i], word[i + 1])
                    pair_counts[old_p] -= wf
                    dirty_pairs.add(old_p)

                # Merge best_pair left-to-right
                new_word: List[int] = []
                i = 0
                w_len = len(word)
                while i < w_len:
                    if i < w_len - 1 and word[i] == p0 and word[i + 1] == p1:
                        new_word.append(new_id)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                words[w_idx] = new_word

                # Add all new pairs of the updated word
                for i in range(len(new_word) - 1):
                    new_p = (new_word[i], new_word[i + 1])
                    pair_counts[new_p] += wf
                    pair_words[new_p].add(w_idx)
                    dirty_pairs.add(new_p)

            for dp in dirty_pairs:
                cnt = pair_counts.get(dp, 0)
                if cnt >= min_frequency:
                    heapq.heappush(heap, (-cnt, dp))

            if verbose and ((merge_step + 1) % 500 == 0 or merge_step + 1 == num_merges):
                print(
                    f"[BPE] merge {merge_step + 1}/{num_merges} "
                    f"id={new_id} freq={best_count}"
                )

        return self

    def _encode_bytes_chunk(self, raw_bytes: bytes) -> Tuple[int, ...]:
        """Apply learned BPE merges to a single pre-tokenized UTF-8 byte chunk."""
        cached = self._encode_cache.get(raw_bytes)
        if cached is not None:
            return cached

        ids = [BASE_BYTE_OFFSET + b for b in raw_bytes]
        if len(ids) >= 2 and self.merges:
            merges = self.merges
            while len(ids) >= 2:
                best_pair: Optional[Tuple[int, int]] = None
                best_rank = 1 << 60
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    rank = merges.get(pair)
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_pair = pair

                if best_pair is None:
                    break

                p0, p1 = best_pair
                new_ids: List[int] = []
                i = 0
                n = len(ids)
                while i < n:
                    if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
                        new_ids.append(best_rank)
                        i += 2
                    else:
                        new_ids.append(ids[i])
                        i += 1
                ids = new_ids

        result = tuple(ids)
        if len(self._encode_cache) < 100_000:
            self._encode_cache[raw_bytes] = result
        return result

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode string (including optional embedded special tokens) to token IDs."""
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)

        if text:
            for segment in self._special_re.split(text):
                if not segment:
                    continue
                sp_id = self.special_tokens.get(segment)
                if sp_id is not None:
                    ids.append(sp_id)
                else:
                    for chunk in self._chunk_re.findall(segment):
                        raw = chunk.encode("utf-8")
                        if raw:
                            ids.extend(self._encode_bytes_chunk(raw))

        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into a UTF-8 string."""
        parts: List[str] = []
        byte_buf = bytearray()

        for tok_id in ids:
            tok_id = int(tok_id)
            if tok_id in self.id_to_special:
                if not skip_special_tokens:
                    if byte_buf:
                        parts.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    parts.append(self.id_to_special[tok_id])
                continue

            tok_bytes = self.id_to_bytes.get(tok_id)
            if tok_bytes is not None:
                byte_buf.extend(tok_bytes)

        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def save(self, path: str) -> None:
        """Serialize tokenizer vocabulary and merges to JSON."""
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "version": 1,
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
            "merges": [[a, b, m] for a, b, m in self.merge_list],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "BytePairTokenizer":
        """Load a serialized BytePairTokenizer from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        tok = cls(pattern=payload.get("pattern", DEFAULT_PRETOKENIZE_PATTERN))
        for a, b, m in payload.get("merges", []):
            pair = (int(a), int(b))
            merged_id = int(m)
            tok.merges[pair] = merged_id
            tok.merge_list.append((pair[0], pair[1], merged_id))
            tok.id_to_bytes[merged_id] = (
                tok.id_to_bytes[pair[0]] + tok.id_to_bytes[pair[1]]
            )
        return tok

    def evaluate_intrinsic(self, texts: List[str]) -> Dict[str, float]:
        """Compute intrinsic tokenizer quality metrics on a list of texts."""
        total_bytes = 0
        total_tokens = 0
        total_words = 0
        unk_count = 0
        exact_roundtrips = 0

        for text in texts:
            total_bytes += len(text.encode("utf-8"))
            total_words += len(text.split())
            ids = self.encode(text, add_bos=False, add_eos=False)
            total_tokens += len(ids)
            unk_count += sum(1 for tid in ids if tid == self.unk_token_id)
            decoded = self.decode(ids, skip_special_tokens=False)
            if decoded == text:
                exact_roundtrips += 1

        n_texts = max(len(texts), 1)
        compression_ratio = total_bytes / total_tokens if total_tokens > 0 else 0.0
        tokens_per_word = total_tokens / total_words if total_words > 0 else 0.0
        unk_rate = unk_count / total_tokens if total_tokens > 0 else 0.0
        roundtrip_exact_rate = exact_roundtrips / n_texts

        return {
            "compression_ratio": float(compression_ratio),
            "tokens_per_word": float(tokens_per_word),
            "unk_rate": float(unk_rate),
            "roundtrip_exact_rate": float(roundtrip_exact_rate),
            "vocab_size": int(self.vocab_size),
        }
