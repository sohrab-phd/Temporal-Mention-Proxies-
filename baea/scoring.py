"""Pinned TempRAGEval/MRAG answer scoring; historical baea/metrics.py is unchanged.

Contract: MRAG 19f3bcf9a365f9379e12edc13bec96c9ec557e1a,
pre_contriever.py, temp_eval.py::normalize, utils.py::_str_f1/max_token_f1,
reader.py normalization at rag_acc/rag_f1 call sites. No alias cleanup beyond
the official exact ' | ' split and strip. Empty/duplicate alternatives remain.
"""
from collections import Counter
import re
import string
import unicodedata

VERSION = 'REV07.1-pinned-MRAG-alias-scoring-v1'
SEPARATOR = ' | '


def reference_answers(field: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in field.split(SEPARATOR))


def normalize(text: str) -> str:
    text = unicodedata.normalize('NFD', text).lower()
    text = ''.join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def score(prediction: str, field: str) -> dict[str, float]:
    predicted = normalize(prediction)
    refs = tuple(normalize(a) for a in reference_answers(field))
    pt = predicted.lower().strip().split()
    f1s = []
    for answer in refs:
        at = answer.lower().strip().split()
        common = sum((Counter(pt) & Counter(at)).values())
        if common == 0:
            f1s.append(0.0)
        else:
            precision = 1.0 * common / len(pt)
            recall = 1.0 * common / len(at)
            f1s.append(2 * precision * recall / (precision + recall))
    return dict(em=float(predicted in refs), f1=max(f1s))


def external_score(prediction: str, answers: list[str]) -> dict[str, float]:
    """TempReason structured references: no NFD and no pipe splitting."""
    if not isinstance(answers, list) or not answers or not all(isinstance(a, str) for a in answers):
        raise ValueError('A nonempty official reference list is required')

    def external_normalize(text):
        text = ''.join(char for char in text.lower() if char not in string.punctuation)
        return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())

    predicted = external_normalize(prediction)
    tokens = predicted.split()
    references = [external_normalize(answer) for answer in answers]
    f1 = []
    for reference in references:
        expected = reference.split()
        common = sum((Counter(tokens) & Counter(expected)).values())
        f1.append(2 * common / (len(tokens) + len(expected)) if common else 0.0)
    return dict(em=float(predicted in references), f1=max(f1))
