"""Known embedding dimensions for supported models."""

MODEL_DIMS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "all-MiniLM-L6-v2": 384,
    "BAAI/bge-small-en-v1.5": 512,
    "BAAI/bge-base-en-v1.5": 768,
}


def get_embedding_dim(model_name: str) -> int:
    key = model_name.strip()
    if key in MODEL_DIMS:
        return MODEL_DIMS[key]
    for prefix, dim in MODEL_DIMS.items():
        if key.endswith(prefix.split("/")[-1]) or prefix.endswith(key):
            return dim
    return 384
