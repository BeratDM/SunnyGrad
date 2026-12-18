import json
import os

from src.nn import MLP

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "weights")


def _layer_sizes(model) -> list[int]:
    sizes = []
    for i, layer in enumerate(model.layers):
        if i == 0:
            sizes.append(len(layer.neurons[0].w))
        sizes.append(len(layer.neurons))
    return sizes


def save_weights(model: MLP, name: str, meta: dict | None = None) -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    path = os.path.join(WEIGHTS_DIR, f"{name}.json")

    params = [p.data for p in model.parameters()]
    data = {
        "layer_sizes": _layer_sizes(model),
        "num_params": len(params),
        "params": params,
    }
    if meta:
        data.update(meta)

    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(params)} weights to {path}")


def load_weights(model: MLP, name: str) -> bool:
    path = os.path.join(WEIGHTS_DIR, f"{name}.json")
    if not os.path.exists(path):
        return False

    with open(path) as f:
        data = json.load(f)

    params = model.parameters()
    values = data.get("params", [])
    if len(values) != len(params):
        print(
            f"Warning: weight file has {len(values)} values but model has {len(params)} "
            f"parameters; skipping load."
        )
        return False

    for p, v in zip(params, values):
        p.data = float(v)

    print(f"Loaded {len(values)} weights from {path}")
    return True
