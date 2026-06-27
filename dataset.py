"""
Dataset for LLM Response Preference Classification.

Kaggle Competition: LLM Classification Fine-tuning

Task: Given a multi-turn prompt and two LLM-generated responses (A and B),
      predict which is better → 3-class softmax (A wins / B wins / Tie).

Architecture (Qwen3-4B decoder-only):
    input_text
    → tokenize via Qwen3 chat template (ends with <|im_start|>assistant\\n)
    → Qwen3 backbone
    → take hidden_state at the LAST position (where model would generate
      its first output token, i.e. "A" / "B" / "Tie")
    → Linear(hidden_dim, 3) classification head
    → softmax → 3 probabilities, matching sample_submission.csv format

This dataset handles the INPUT side: parsing CSV, building the chat text,
and tokenizing. The classification head is defined in the training script
via AutoModelForSequenceClassification(num_labels=3).
"""

import json
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import Dataset


class PreferenceDataset(Dataset):
    """Dataset for LLM response preference classification.

    Args:
        csv_path: Path to train.csv or test.csv.
        tokenizer: HuggingFace tokenizer (e.g., Qwen3 tokenizer).
        max_length: Maximum token length for truncation/padding.
        split: 'train' (includes labels) or 'test' (no labels).
        add_generation_prompt: Whether to append the assistant prompt
            prefix so the classification head sits at the "model about
            to generate its first token" position. Default True — this
            matches the competition's "predict with 1 token" logic.
    """

    def __init__(
        self,
        csv_path: str,
        tokenizer,
        max_length: int = 2048,
        split: str = "train",
        add_generation_prompt: bool = True,
    ):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        self.add_generation_prompt = add_generation_prompt

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        # ── Parse JSON fields ──────────────────────────────────────────
        prompt_msgs = self._parse_json(row["prompt"])
        response_a = self._parse_json(row["response_a"])
        response_b = self._parse_json(row["response_b"])

        # ── Optional: model identifiers (only in train.csv) ────────────
        model_a = row.get("model_a", None)
        model_b = row.get("model_b", None)

        # ── Build text & tokenize ──────────────────────────────────────
        text = self._build_text(prompt_msgs, response_a, response_b,
                                model_a, model_b)
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=False,             # 👈 改为 False，不在这里填充
            max_length=self.max_length, # 依然保留最大截断上限
            return_tensors="pt",
        )
        result = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }

        # ── Label: 0 = A wins, 1 = B wins, 2 = Tie ─────────────────────
        if self.split == "train":
            wa = row["winner_model_a"]
            wb = row["winner_model_b"]
            # wt = row["winner_tie"]

            if wa == 1:
                label = 0
            elif wb == 1:
                label = 1
            else:
                label = 2

            result["labels"] = torch.tensor(label, dtype=torch.long)

        return result

    # ── Private helpers ────────────────────────────────────────────────

    @staticmethod
    def _parse_json(value) -> list[str]:
        """Safely parse a JSON string-array field."""
        if isinstance(value, list):
            return value
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
            return [str(parsed)]
        except (json.JSONDecodeError, TypeError):
            return [str(value)]

    @staticmethod
    def _flatten_turn(turn) -> str:
        """Flatten one response turn — handles both str and list[str] (multi-fragment)."""
        if isinstance(turn, str):
            return turn
        if isinstance(turn, list):
            return "\n".join(str(t) for t in turn)
        return str(turn)

    def _build_text(
        self,
        prompt_msgs: list[str],
        response_a: list[str],
        response_b: list[str],
        model_a: Optional[str] = None,
        model_b: Optional[str] = None,
    ) -> str:
        """Build the full input string using Qwen3 chat template.

        Reconstructs two complete multi-turn conversations (User + Assistant A,
        User + Assistant B) side by side in a single user message, so the model
        sees each response in its proper turn context when comparing.

        Ends with <|im_start|>assistant\\n so the classification head
        sees the hidden state at the "model about to answer" position.
        """
        # ── 1. Reconstruct complete Conversation A (turn by turn) ──────
        conv_a_parts = []
        for i, user_msg in enumerate(prompt_msgs):
            conv_a_parts.append(f"User: {user_msg}")
            if i < len(response_a):
                conv_a_parts.append(f"Assistant A: {self._flatten_turn(response_a[i])}")
        # Tail turns in response_a beyond prompt length (edge case)
        for j in range(len(prompt_msgs), len(response_a)):
            conv_a_parts.append(f"Assistant A: {self._flatten_turn(response_a[j])}")
        conv_a_text = "\n\n".join(conv_a_parts)

        # ── 2. Reconstruct complete Conversation B (turn by turn) ──────
        conv_b_parts = []
        for i, user_msg in enumerate(prompt_msgs):
            conv_b_parts.append(f"User: {user_msg}")
            if i < len(response_b):
                conv_b_parts.append(f"Assistant B: {self._flatten_turn(response_b[i])}")
        # Tail turns in response_b beyond prompt length (edge case)
        for j in range(len(prompt_msgs), len(response_b)):
            conv_b_parts.append(f"Assistant B: {self._flatten_turn(response_b[j])}")
        conv_b_text = "\n\n".join(conv_b_parts)

        # ── 3. Single evaluation prompt — avoids consecutive user roles ──
        comparison = (
            "You are an expert judge. Below are two parallel conversations "
            "between a User and two different AI assistants (Assistant A and "
            "Assistant B).\n\n"
            "=== CONVERSATION A ===\n"
            f"{conv_a_text}\n\n"
            "=== CONVERSATION B ===\n"
            f"{conv_b_text}\n\n"
            "Based on the helpfulness, accuracy, and coherence of the "
            "assistants' responses across the entire conversation, which "
            "assistant performed better?\n"
            "A. Assistant A is better\n"
            "B. Assistant B is better\n"
            "C. Tie (both are equally good / both have issues)"
        )

        messages = [{"role": "user", "content": comparison}]

        # Render via Qwen3 chat template.
        # add_generation_prompt=True → text ends with "<|im_start|>assistant\n"
        # The classification head will take the hidden state at this position.
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=self.add_generation_prompt,
        )
        return text


def make_collate_fn(tokenizer):
    """Factory: returns a collate_fn with dynamic per-batch padding.

    Usage:
        from functools import partial
        collate_fn = make_collate_fn(tokenizer)
        loader = DataLoader(ds, batch_size=8, collate_fn=collate_fn)

    Dynamic padding pads each batch only to its longest sample (instead of
    a fixed max_length), saving compute and memory on wasted PAD tokens.
    The tokenizer's padding_side / truncation_side settings are respected.
    """

    def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
        input_ids_list = [item["input_ids"] for item in batch]

        # tokenizer.pad() auto-pads to the longest sequence in this batch
        batch_padded = tokenizer.pad(
            [{"input_ids": ids} for ids in input_ids_list],
            padding=True,
            return_tensors="pt",
        )

        result = {
            "input_ids": batch_padded["input_ids"],
            "attention_mask": batch_padded["attention_mask"],
        }

        if "labels" in batch[0]:
            result["labels"] = torch.stack([item["labels"] for item in batch])

        return result

    return collate_fn


# ── Smoke-test (runs when you do: python dataset.py) ─────────────────
if __name__ == "__main__":
    import os
    from transformers import AutoTokenizer

    # Local model path (downloaded from ModelScope)
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "Qwen", "Qwen3-4B")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH!r}. "
            f"Download it first via ModelScope."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 左填充 + 左截断：确保 <|im_start|>assistant\n 始终在序列末尾
    # AutoModelForSequenceClassification 取 hidden_state[:, -1, :]，
    # 右填充/右截断会导致分类头看到的是 PAD token 而非目标位置
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    ds = PreferenceDataset("data/train.csv", tokenizer, max_length=9192, split="train")
    print(f"Dataset size: {len(ds)}")

    sample = ds[0]
    print(f"input_ids shape: {sample['input_ids'].shape}")
    print(f"label: {sample['labels'].item()}  (0=A, 1=B, 2=Tie)")

    # Decode — check the last ~200 chars to verify generation prompt
    decoded = tokenizer.decode(sample["input_ids"], skip_special_tokens=False)
    print(f"\n--- Last 500 chars (check for <|im_start|>assistant) ---")
    print(decoded[-500:])
