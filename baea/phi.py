"""Phi reader on exact source-visible evidence, without a second token cap."""

import hashlib
from pathlib import Path
import time

from .attention import BACKEND_NAME, register_backend
from .checkpoint import checkpoint_streaming, quantized_state_fingerprint
from .reader import SYSTEM_PROMPT


def visible_content(passages):
    return [{key: passage[key] for key in ("passage_id", "title", "text")}
            for passage in passages]


def build_exact_prompt(tokenizer, query, visible, context_cap=8192, max_new_tokens=64):
    if not visible or len({row["passage_id"] for row in visible}) != len(visible):
        raise ValueError("Distinct nonempty evidence required")
    blocks = [f"Evidence {index}\nTitle: {row['title']}\nText: {row['text']}"
              for index, row in enumerate(visible, 1)]
    user = "\n\n".join(blocks) + "\n\nQuestion: " + query.question + "\nAnswer:"
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if len(tokens) + max_new_tokens > context_cap:
        raise ValueError("Phi context overflow; evidence is never truncated or dropped")
    return prompt, tokens


class PhiReader:
    """Local NF4 reader with source-tensor audit and realized-state fingerprint."""

    def __init__(self, directory: Path, *, seed=20261008, context_cap=8192, max_new_tokens=64):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

        if not torch.cuda.is_available():
            raise RuntimeError("Phi inference requires CUDA; CPU fallback is disabled")
        if min(context_cap, max_new_tokens) < 1 or max_new_tokens >= context_cap:
            raise ValueError("Invalid generation/context caps")
        print("Execution device: CUDA", flush=True)
        register_backend()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.context_cap, self.max_new_tokens = context_cap, max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        self.tensor_audit = []
        with checkpoint_streaming(self.tensor_audit):
            self.model = AutoModelForCausalLM.from_pretrained(
                directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                dtype=torch.float16, device_map={"": 0}, quantization_config=quantization,
                attn_implementation=BACKEND_NAME).eval()
        if not self.tensor_audit or not all(row["restored_bytes_identical"] for row in self.tensor_audit):
            raise ValueError("Source tensor byte validation absent")
        self.state_sha256 = quantized_state_fingerprint(self.model)
        self.generation = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
            eos_token_id=self.model.generation_config.eos_token_id, pad_token_id=self.tokenizer.pad_token_id)
        self.generation.temperature = self.generation.top_p = self.generation.top_k = None

    def answer(self, query, visible):
        import torch

        prompt, ids = build_exact_prompt(
            self.tokenizer, query, visible, self.context_cap, self.max_new_tokens)
        tokens = {"input_ids": torch.tensor([ids], device=self.model.device),
                  "attention_mask": torch.ones((1, len(ids)), dtype=torch.long, device=self.model.device)}
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.inference_mode():
            generated = self.model.generate(**tokens, generation_config=self.generation)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        completion = generated[0, len(ids):].tolist()
        return dict(prediction=self.tokenizer.decode(completion, skip_special_tokens=True).strip(),
                    execution_device="CUDA", state_sha256=self.state_sha256,
                    prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    prompt_tokens=len(ids), generated_token_ids=completion, generated_tokens=len(completion),
                    generation_seconds=elapsed, hit_output_token_cap=len(completion) == self.max_new_tokens,
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    visible_passages=visible_content(visible))
