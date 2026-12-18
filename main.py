import sys

from src.io import load_weights, save_weights
from src.nn import MLP

# Training data (4 sets of 3 value inputs)
xs = [
    [4.0, 3.0, -1.0, 5.0, 9.3],
    [3.6, -7.0, 2.5, -7.0, 0.0],
    [1.5, 1.2, 4.0, -1.0, -1.5],
    [1.0, 3.0, -1.0, 7.0, 1.0],
    [4.0, 1.0, 0.0, 3.0, -9.0],
]
ys = [1.0, -1.0, -1.0, 1.0, 0.2]  # desired targets for each set of input


def input_size_log(expected_input_size):
    # check training data input size against the model's first layer input size
    short_count = sum(1 for x in xs if len(x) < expected_input_size)
    long_count = sum(1 for x in xs if len(x) > expected_input_size)

    if short_count:
        print(
            f"Input check: model expects {expected_input_size} input values, "
            f"but {short_count} training sets provide fewer "
        )
        print(
            f"Warning: those examples train on incomplete input, so some weights "
            f"will never receive gradients from them."
        )

    if long_count:
        print(
            f"Input check: model expects {expected_input_size} input values, "
            f"but {long_count} training sets provide more "
        )
        print(f"Info: extra input values beyond {expected_input_size} will be ignored.")


def train(
    name: str, epochs: int = 20, lr: float = 0.1, layer_sizes: list[int] | None = None
) -> MLP:
    if layer_sizes is None:
        layer_sizes = [3, 4, 4, 1]

    input_size = layer_sizes[0]
    model = MLP(input_size, layer_sizes[1:])
    load_weights(model, name)

    input_size_log(expected_input_size=input_size)
    print("Training starting...\n")

    for k in range(epochs):
        # forward pass
        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

        # backward pass
        model.zero_grad()
        loss.backward()

        # update (Gradient Descent)
        for p in model.parameters():
            p.data += -lr * p.grad

        print(k, loss.data, [float(y.data) for y in ypred])

    save_weights(model, name, meta={"epochs": epochs, "lr": lr})
    return model


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python main.py <weight_model_name> [epochs] [lr] [layer_sizes]")
        print('Example: python main.py default 20 0.1 "3,4,4,1"')
        sys.exit(1)

    name = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    layer_sizes = (
        [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
    )

    train(name, epochs=epochs, lr=lr, layer_sizes=layer_sizes)


if __name__ == "__main__":
    main()
