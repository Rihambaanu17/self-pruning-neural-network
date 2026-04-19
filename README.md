# Self-Pruning Neural Network

This project implements a neural network that learns to prune its own weak connections during training using learnable gate parameters.

## Features
- Custom PrunableLinear layer
- Sigmoid gate mechanism
- L1 sparsity regularization
- CIFAR-10 image classification

## Result
Test Accuracy: 36.7%

## Run
python train.py