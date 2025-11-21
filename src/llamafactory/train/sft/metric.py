# Copyright 2025 HuggingFace Inc., THUDM, and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library and the THUDM's ChatGLM implementation.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
# https://github.com/THUDM/ChatGLM-6B/blob/main/ptuning/main.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
from transformers.utils import is_nltk_available

from ...extras.constants import IGNORE_INDEX
from ...extras.misc import numpify
from ...extras.packages import is_jieba_available, is_rouge_available


if TYPE_CHECKING:
    from transformers import EvalPrediction, PreTrainedTokenizer


if is_jieba_available():
    import jieba  # type: ignore


if is_nltk_available():
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu  # type: ignore


if is_rouge_available():
    from rouge_chinese import Rouge  # type: ignore


def eval_logit_processor(logits: "torch.Tensor", labels: "torch.Tensor") -> "torch.Tensor":
    r"""Compute the token with the largest likelihood to reduce memory footprint."""
    if isinstance(logits, (list, tuple)):
        if logits[0].dim() == 3:  # (batch_size, seq_len, vocab_size)
            logits = logits[0]
        else:  # moe models have aux loss
            logits = logits[1]

    if logits.dim() != 3:
        raise ValueError("Cannot process the logits.")

    return torch.argmax(logits, dim=-1)


@dataclass
class ComputeAccuracy:
    r"""Compute accuracy and support `batch_eval_metrics`."""

    def _dump(self) -> Optional[dict[str, float]]:
        result = None
        if hasattr(self, "score_dict"):
            result = {k: float(np.mean(v)) for k, v in self.score_dict.items()}

        self.score_dict = {"accuracy": []}
        return result

    def __post_init__(self):
        self._dump()

    def __call__(self, eval_preds: "EvalPrediction", compute_result: bool = True) -> Optional[dict[str, float]]:
        preds, labels = numpify(eval_preds.predictions), numpify(eval_preds.label_ids)
        for i in range(len(preds)):
            pred, label = preds[i, :-1], labels[i, 1:]
            label_mask = label != IGNORE_INDEX
            self.score_dict["accuracy"].append(np.mean(pred[label_mask] == label[label_mask]))

        if compute_result:
            return self._dump()


@dataclass
class ComputeSimilarity:
    r"""Compute text similarity scores and support `batch_eval_metrics`.

    Wraps the tokenizer into metric functions, used in CustomSeq2SeqTrainer.
    """

    tokenizer: "PreTrainedTokenizer"

    def _dump(self) -> Optional[dict[str, float]]:
        result = None
        if hasattr(self, "score_dict"):
            result = {k: float(np.mean(v)) for k, v in self.score_dict.items()}

        self.score_dict = {"rouge-1": [], "rouge-2": [], "rouge-l": [], "bleu-4": []}
        return result

    def __post_init__(self):
        self._dump()

    def __call__(self, eval_preds: "EvalPrediction", compute_result: bool = True) -> Optional[dict[str, float]]:
        preds, labels = numpify(eval_preds.predictions), numpify(eval_preds.label_ids)

        preds = np.where(preds != IGNORE_INDEX, preds, self.tokenizer.pad_token_id)
        labels = np.where(labels != IGNORE_INDEX, labels, self.tokenizer.pad_token_id)

        decoded_preds = self.tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)

        for pred, label in zip(decoded_preds, decoded_labels):
            hypothesis = list(jieba.cut(pred))
            reference = list(jieba.cut(label))

            if len(" ".join(hypothesis).split()) == 0 or len(" ".join(reference).split()) == 0:
                result = {"rouge-1": {"f": 0.0}, "rouge-2": {"f": 0.0}, "rouge-l": {"f": 0.0}}
            else:
                rouge = Rouge()
                scores = rouge.get_scores(" ".join(hypothesis), " ".join(reference))
                result = scores[0]

            for k, v in result.items():
                self.score_dict[k].append(round(v["f"] * 100, 4))

            bleu_score = sentence_bleu([list(label)], list(pred), smoothing_function=SmoothingFunction().method3)
            self.score_dict["bleu-4"].append(round(bleu_score * 100, 4))

        if compute_result:
            return self._dump()


@dataclass
class RiskyClassStats:
    r"""Simple confusion-matrix counters for a single risky level label.

    Example:
        >>> stats = RiskyClassStats(label="SAFE")
        >>> stats.true_positive = 4
        >>> stats.false_positive = 1
        >>> round(stats.precision(), 2)
        0.8
    """

    label: str
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def precision(self) -> float:
        """Return precision for the class, guarding against zero division."""

        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 0.0

    def recall(self) -> float:
        """Return recall for the class, guarding against zero division."""

        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 0.0


@dataclass
class ComputeRiskyLevelMetrics:
    r"""Parse JSON generations and report accuracy/precision/recall by class.

    The metric expects generations that end with a JSON object containing a
    ``risky_level`` field (matching the dataset schema). It decodes predictions
    and labels with the tokenizer, extracts the label for each sample, and
    updates per-class confusion-matrix counters. The returned metrics include:

    - ``risky_accuracy``: overall accuracy for the split
    - ``risky_precision_<class>`` and ``risky_recall_<class>`` per label
    - ``risky_parse_rate``: share of samples where a prediction JSON is parsed

    Example:
        >>> metric = ComputeRiskyLevelMetrics(tokenizer=fake_tokenizer)
        >>> scores = metric(eval_preds=fake_eval_prediction)
        >>> scores["risky_accuracy"]
        0.92
    """

    tokenizer: "PreTrainedTokenizer"
    label_field: str = "risky_level"
    levels: tuple[str, ...] = ("SAFE", "LOW", "HIGH")

    def __post_init__(self) -> None:
        self._reset_state()

    def __call__(self, eval_preds: "EvalPrediction", compute_result: bool = True) -> Optional[dict[str, float]]:
        """Update metrics from a batch of predictions and optionally return them."""

        preds = numpify(eval_preds.predictions)
        labels = numpify(eval_preds.label_ids)
        pred_texts = self._decode(preds)
        label_texts = self._decode(labels)
        for pred_text, label_text in zip(pred_texts, label_texts):
            truth = self._parse_label(label_text)
            if truth is None:
                continue
            self.total += 1
            guess = self._parse_label(pred_text)
            if guess is not None:
                self.parsed += 1
            self._update_counters(truth=truth, guess=guess)

        if compute_result:
            return self._finalize()

    def _decode(self, tokens: np.ndarray) -> list[str]:
        """Convert token ids to strings, masking ignored positions."""

        padded = np.where(tokens != IGNORE_INDEX, tokens, self.tokenizer.pad_token_id)
        return self.tokenizer.batch_decode(padded, skip_special_tokens=True)

    def _update_counters(self, truth: str, guess: Optional[str]) -> None:
        """Accumulate true/false positives based on a single comparison."""

        truth_stats = self._ensure_class_stats(truth)
        if guess is None:
            truth_stats.false_negative += 1
            return

        guess_stats = self._ensure_class_stats(guess)
        if guess == truth:
            truth_stats.true_positive += 1
            self.correct += 1
        else:
            truth_stats.false_negative += 1
            guess_stats.false_positive += 1

    def _finalize(self) -> dict[str, float]:
        """Return metric dict and reset internal counters."""

        metrics: dict[str, float] = {}
        denom = self.total if self.total else 1
        metrics["risky_accuracy"] = self.correct / denom
        metrics["risky_parse_rate"] = self.parsed / denom
        for label, stats in self.class_stats.items():
            suffix = label.lower()
            metrics[f"risky_precision_{suffix}"] = stats.precision()
            metrics[f"risky_recall_{suffix}"] = stats.recall()

        self._reset_state()
        return metrics

    def _reset_state(self) -> None:
        """Reset bookkeeping for the next evaluation loop."""

        self.class_stats = {label: RiskyClassStats(label=label) for label in self.levels}
        self.correct = 0
        self.total = 0
        self.parsed = 0

    def _ensure_class_stats(self, label: str) -> RiskyClassStats:
        """Return (and lazily create) stats for a label."""

        normalized = label.strip().upper()
        if normalized not in self.class_stats:
            self.class_stats[normalized] = RiskyClassStats(label=normalized)
        return self.class_stats[normalized]

    def _parse_label(self, payload: str) -> Optional[str]:
        """Extract the target label from a JSON snippet inside ``payload``."""

        snippet = self._extract_json_candidate(payload)
        if snippet is None:
            return None
        try:
            data = json.loads(snippet)
        except json.JSONDecodeError:
            return None
        label = data.get(self.label_field)
        if isinstance(label, str):
            return label.strip().upper()
        return None

    def _extract_json_candidate(self, text: str) -> Optional[str]:
        """Return the last JSON object that mentions ``label_field``."""

        cleaned = text.strip()
        if not cleaned:
            return None
        candidate = None
        depth = 0
        start = None
        for idx, char in enumerate(cleaned):
            if char == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif char == "}":
                if depth:
                    depth -= 1
                    if depth == 0 and start is not None:
                        snippet = cleaned[start : idx + 1]
                        if self.label_field in snippet:
                            candidate = snippet
        if candidate is not None:
            return candidate
        return cleaned if cleaned.startswith("{") and cleaned.endswith("}") else None
