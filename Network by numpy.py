import numpy as np

# Simple training data
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]]) # XOR Problem

# Network architecture
input_size, hidden_size, output_size = 2, 4, 1

# Weights
W1 = np.random.randn(input_size, hidden_size)
W2 = np.random.randn(hidden_size, output_size)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Network training
for epoch in range(10000):
# Forward
    layer1 = sigmoid(np.dot(X, W1))
    output = sigmoid(np.dot(layer1, W2))

# Backpropagation
    output_error = y - output
    output_delta = output_error * sigmoid_derivative(output)

    layer1_error = output_delta.dot(W2.T)
    layer1_delta = layer1_error * sigmoid_derivative(layer1)

# Update weights
    W2 += layer1.T.dot(output_delta)
    W1 += X.T.dot(layer1_delta)

print("Final output:")
print(output.round(2))