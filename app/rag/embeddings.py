"""Local mean-pooled multilingual E5. Loading never downloads anything."""
import hashlib
import json
from pathlib import Path

import numpy as np

E5 = {
    "name": "Xenova/multilingual-e5-small@761b726dd34fb83930e26aab4e9ac3899aa1fa78",
    "model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "max_tokens": 512,
}


class Encoder:
    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        folder = Path(directory)
        definition = folder / "e5.json"
        model = json.loads(definition.read_text(encoding="utf8")) if definition.exists() else E5
        for name in ("tokenizer.json", "model_quantized.onnx"):
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != model[name]:
                    raise ValueError("Embedding file integrity failure")
        self.model_id = model["name"] + ":" + hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()
        self.limit = min(int(model["max_tokens"]), 512)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {x.name for x in self.session.get_inputs()}
        self.dim = int(self.session.get_outputs()[0].shape[-1])

    def count(self, text):
        return len(self.tokenizer.encode(text).ids)

    def encode(self, texts, batch_size=8):
        if not 1 <= batch_size <= 64:
            raise ValueError("Invalid batch size")
        result = []
        for start in range(0, len(texts), batch_size):
            items = self.tokenizer.encode_batch(texts[start:start+batch_size])
            width = max(len(x.ids) for x in items)
            if width > self.limit:
                raise ValueError("Input exceeds embedding limit")
            ids = np.full((len(items), width), self.tokenizer.token_to_id("<pad>"), dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, item in enumerate(items):
                ids[i, :len(item.ids)] = item.ids
                mask[i, :len(item.ids)] = 1
            data = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
            hidden = self.session.run(None, {k: data[k] for k in self.inputs})[0]
            pooled = (hidden * mask[:, :, None].astype("float32")).sum(axis=1)
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.all(np.isfinite(norm) & (norm > 0)):
                raise ValueError("Invalid embedding")
            result.append(pooled / norm)
        return np.vstack(result) if result else np.empty((0, self.dim), dtype=np.float32)
