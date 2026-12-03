"""Local BGE CLS embeddings; no model code or network access at inference."""
from __future__ import annotations

from pathlib import Path

EMBEDDING_VERSION = 'bge-small-en-v1.5-cls-fp32-v1'
QUERY_INSTRUCTION = 'Represent this sentence for searching relevant passages: '


class BGEEncoder:
    def __init__(self, directory: Path, *, device: str = 'cuda', batch_size: int = 16):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        if not str(device).startswith('cuda') or not torch.cuda.is_available():
            raise RuntimeError('BGE inference requires CUDA; CPU fallback is disabled')
        print('Execution device: CUDA', flush=True)
        self.device, self.batch_size = device, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                              use_safetensors=True, dtype=torch.float32).to(device).eval()

    def encode(self, texts: list[str], *, query: bool = False):
        import numpy as np
        import torch
        if not texts:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float32), []
        inputs = [QUERY_INSTRUCTION + text if query else text for text in texts]
        # Record pre-truncation lengths: embedding truncation must be visible.
        lengths = [len(self.tokenizer.encode(text, add_special_tokens=True)) for text in inputs]
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(inputs), self.batch_size):
                tokens = self.tokenizer(inputs[start:start+self.batch_size], padding=True, truncation=True,
                                        max_length=512, return_tensors='pt').to(self.device)
                hidden = self.model(**tokens).last_hidden_state[:, 0]
                vectors.append(torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy())
        return np.concatenate(vectors).astype(np.float32), lengths

    def score(self, question: str, passages: list[str]):
        query_vector, query_lengths = self.encode([question], query=True)
        passage_vectors, lengths = self.encode(passages)
        return (passage_vectors @ query_vector[0]).tolist(), passage_vectors, {
            'execution_device': 'CUDA',
            'query_tokens_before_truncation': query_lengths[0],
            'passage_tokens_before_truncation': lengths,
            'query_truncated': query_lengths[0] > 512,
            'passage_truncated_count': sum(length > 512 for length in lengths),
        }
