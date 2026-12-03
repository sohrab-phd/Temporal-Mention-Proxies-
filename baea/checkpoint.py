"""Bounded-memory checkpoint I/O; official safetensors parser, unchanged math."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct

VERSION = 'one-tensor-official-safetensors-byte-parser-v1'

class StreamSlice:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name
    def get_dtype(self):
        return self.owner.header[self.name]['dtype']
    def get_shape(self):
        return self.owner.header[self.name]['shape']
    def __getitem__(self, key):
        if key is not Ellipsis:
            raise ValueError('Only whole-tensor materialization is supported')
        import torch
        from safetensors.torch import load
        entry = self.owner.header[self.name]
        start, end = entry['data_offsets']
        with self.owner.path.open('rb') as handle:
            handle.seek(self.owner.data_start + start)
            raw = handle.read(end - start)
        if len(raw) != end - start:
            raise ValueError('Truncated checkpoint tensor')
        # Rebase offsets only. Payload, dtype and shape are unchanged.
        header = json.dumps({self.name: dict(entry, data_offsets=[0, len(raw)])},
                            separators=(',', ':')).encode('utf-8')
        header += b' ' * (-len(header) % 8)
        blob = struct.pack('<Q', len(header)) + header + raw
        tensor = load(blob)[self.name]
        del blob
        digest = hashlib.sha256(raw).hexdigest()
        restored = memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())
        if hashlib.sha256(restored).hexdigest() != digest:
            raise ValueError('Official parser changed tensor bytes')
        self.owner.audit.append({'file': self.owner.path.name, 'tensor': self.name,
                                 'dtype': entry['dtype'], 'shape': entry['shape'],
                                 'bytes': len(raw), 'payload_sha256': digest,
                                 'restored_bytes_identical': True})
        return tensor

class StreamSafeOpen:
    def __init__(self, filename, framework='pt', device='cpu', *, audit):
        if framework != 'pt' or device not in ('cpu', None):
            raise ValueError('Only CPU PyTorch checkpoint reads are supported')
        self.path, self.audit = Path(filename), audit
        size = self.path.stat().st_size
        with self.path.open('rb') as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError('Missing header length')
            header_size = struct.unpack('<Q', prefix)[0]
            if not 2 <= header_size <= min(100_000_000, size - 8):
                raise ValueError('Invalid header length')
            self.header = json.loads(handle.read(header_size))
        self.data_start = 8 + header_size
        ranges = []
        for name, entry in self.header.items():
            if name == '__metadata__':
                continue
            start, end = entry['data_offsets']
            if not (isinstance(start, int) and isinstance(end, int)
                    and 0 <= start <= end <= size - self.data_start):
                raise ValueError('Invalid tensor offsets')
            ranges.append((start, end))
        cursor = 0
        for start, end in sorted(ranges):
            if start != cursor:
                raise ValueError('Overlapping or unindexed checkpoint bytes')
            cursor = end
        if cursor != size - self.data_start:
            raise ValueError('Trailing unindexed checkpoint bytes')
    def keys(self):
        return [key for key in self.header if key != '__metadata__']
    def get_slice(self, name):
        if name not in self.keys():
            raise KeyError(name)
        return StreamSlice(self, name)
    def get_tensor(self, name):
        return self.get_slice(name)[...]
    def metadata(self):
        return self.header.get('__metadata__')
    def __enter__(self):
        return self
    def __exit__(self, *_):
        return False

@contextmanager
def checkpoint_streaming(audit):
    """Process-local replacement of file I/O only; always restore the library."""
    import transformers.modeling_utils as loading
    original = loading.safe_open
    loading.safe_open = lambda filename, framework='pt', device='cpu': StreamSafeOpen(
        filename, framework, device, audit=audit)
    try:
        yield
    finally:
        loading.safe_open = original


def quantized_state_fingerprint(model):
    """Hash all realized state entries, including bitsandbytes quantization state."""
    import torch
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError('Non-tensor model state entry')
        descriptor = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(',', ':')).encode()
        digest.update(struct.pack('<Q', len(descriptor)))
        digest.update(descriptor)
        raw = tensor.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()
