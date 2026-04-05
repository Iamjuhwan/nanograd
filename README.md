# nanograd 🔬

A tiny autograd engine built from scratch in pure Python.
Supports forward + backward pass, SGD, and Adam.

## Install
pip install -e .

## Usage
from nanograd import Value, MLP, Adam

model = MLP(2, [8, 1])
opt   = Adam(model.parameters(), lr=0.01)

## Features
- Scalar-level autograd via reverse-mode AD
- Operations: +, -, *, /, **, relu, tanh, sigmoid, exp, log
- Optimizers: SGD (with momentum & weight decay), Adam
- Neural net primitives: Neuron, Layer, MLP