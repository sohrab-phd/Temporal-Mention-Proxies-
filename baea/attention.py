"""Repeated-KV SDPA for Turing, preserving Transformers' causal/padding masks.

PyTorch 2.6 GQA cannot use its memory-efficient kernel. Expanding KV heads
explicitly permits that kernel, avoiding the quadratic math-kernel allocation.
No global installed library or model parameters are modified.
"""
ATTENTION_VERSION = 'sdpa-repeated-kv-efficient-v1'
BACKEND_NAME = 'baea_repeated_kv_sdpa'


def repeated_kv_attention(module, query, key, value, attention_mask,
                          dropout=0., scaling=None, is_causal=None, **kwargs):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if kwargs.get('output_attentions', False):
        raise ValueError('This backend does not return attention matrices')
    groups = getattr(module, 'num_key_value_groups', 1)
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    causal = is_causal if is_causal is not None else getattr(module, 'is_causal', True)
    causal = bool(query.shape[2] > 1 and attention_mask is None and causal)
    # Fail explicitly if the GPU kernel is unavailable, rather than allocating
    # the dense attention matrix. CPU is reserved for small mathematical tests.
    backend = SDPBackend.EFFICIENT_ATTENTION if query.is_cuda else SDPBackend.MATH
    with sdpa_kernel(backend):
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=dropout,
            scale=scaling, is_causal=causal, enable_gqa=False)
    return output.transpose(1, 2).contiguous(), None


def register_backend():
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask
    AttentionInterface.register(BACKEND_NAME, repeated_kv_attention)
    AttentionMaskInterface.register(BACKEND_NAME, sdpa_mask)
