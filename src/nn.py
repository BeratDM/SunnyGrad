import random
from src.engine import Value


class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        return []


class Neuron(Module):
    def __init__(self, numberofinputs):
        self.w = [Value(random.uniform(-1, 1)) for count in range(numberofinputs)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, inputs):
        # w *[dot product] inputs + b
        activation = sum((wi * xi for wi, xi in zip(self.w, inputs)), self.b)
        out = activation.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, numberofinputs, numberofoutputs):
        self.neurons = [Neuron(numberofinputs) for count in range(numberofoutputs)]

    def __call__(self, inputs):
        outs = [n(inputs) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):  # Multi-Layer Perceptron
    def __init__(self, numberofinputs, listof_numberof_neurons_foreach_layer):
        # for example MLP(3, [5,5,1]) means 3 layers which 2 of them contains 5 neurons
        # and 1 of them contains single neuron. 3 numerical features as inputs.
        sz = [numberofinputs] + listof_numberof_neurons_foreach_layer
        self.layers = [
            Layer(sz[i], sz[i + 1])
            for i in range(len(listof_numberof_neurons_foreach_layer))
        ]
        # produces the below list for the above example
        # self.layers = [
        #        Layer(3, 5),
        #        Layer(5, 5),
        #        Layer(5, 1)
        #        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
