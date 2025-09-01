from abc import ABC, abstractmethod
import numpy as np
from datasets import get_train, get_test

def get_minibatches(X, Y, batch_size=32, shuffle=False):
  if shuffle:
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
  
  for start in range(0, X.shape[0], batch_size):
    yield X[start:start+batch_size], Y[start:start+batch_size]

class NeuralNetwork:
  def __init__(self):
    self.nodes = []
    self.parameter_nodes = []
  
  def insert_node(self, node):
    if isinstance(node, ParameterNode):
      self.nodes.insert(0, node)
      self.parameter_nodes.append(node)
    elif isinstance(node, ActivationNode):
      self.nodes.append(node)
    else:
      raise Exception("Node must be ParameterNode or ActivationNode!")
  
  def forward(self):
    for node in self.nodes:
      node.forward()
  
  def backward(self):
    for node in reversed(self.nodes):
      node.backward()
  
  def zero_gradients(self):
    for node in self.nodes:
      node.gradient = 0
  
  def update_weights(self, lr):
    for node in self.parameter_nodes:
      node.value -= node.gradient * lr

class Node(ABC):
  @abstractmethod
  def forward(self):
    pass

  @abstractmethod
  def backward(self):
    pass

class ParameterNode(Node):
  def __init__(self, value, neural_network):
    self.value = value
    self.gradient = 0.0
    neural_network.insert_node(self)

  def forward(self):
    return self.value

  def backward(self):
    pass

class ActivationNode(Node):
  def __init__(self, inputs, forward_fn, gradient_fn, neural_network):
    self.inputs = inputs # list of input nodes
    self.forward_fn = forward_fn
    self.gradient_fn = gradient_fn
    self.value = None
    self.gradient = 0.0
    neural_network.insert_node(self)

  def forward(self):
    self.value = self.forward_fn(*[inp.value for inp in self.inputs])
    return self.value

  def backward(self):
    gradient_updates = self.gradient_fn(self.gradient, self.value, [inp.value for inp in self.inputs])
    for input, grad_update in zip(self.inputs, gradient_updates):
      input.gradient += grad_update

np.random.seed(42)
neural_network = NeuralNetwork()

input_batch = None # will be set during training loop
target = None # will be set during training loop

layer_0_size = 18
input_node = ActivationNode(inputs=[], forward_fn=lambda: input_batch, gradient_fn=lambda *_: [], neural_network=neural_network)
layer_0_weight = ParameterNode(np.random.randn(layer_0_size, 144) * 0.01, neural_network=neural_network)
layer_0_bias = ParameterNode(np.zeros((layer_0_size, 1)), neural_network=neural_network)
layer_0_multiply_add = ActivationNode(inputs=[layer_0_weight, layer_0_bias, input_node],
                                      forward_fn=lambda weight_val, bias_val, input_node_val: np.matmul(weight_val, input_node_val) + bias_val,
                                      gradient_fn=lambda grad, value, inputs: [np.matmul(grad, inputs[2].T),
                                                                               np.sum(grad, axis=1, keepdims=True),
                                                                               np.matmul(inputs[0].T, grad)],
                                      neural_network=neural_network)
layer_0_relu = ActivationNode(inputs=[layer_0_multiply_add],
                              forward_fn=lambda inp: np.maximum(0, inp),
                              gradient_fn=lambda grad, value, inputs: [grad * (inputs[0] > 0)],
                              neural_network=neural_network)
layer_0_out = layer_0_relu

layer_1_size = 10
layer_1_weight = ParameterNode(np.random.randn(layer_1_size, layer_0_size) * 0.01, neural_network=neural_network)
layer_1_bias = ParameterNode(np.zeros((layer_1_size, 1)), neural_network=neural_network)
layer_1_multiply_add = ActivationNode(inputs=[layer_1_weight, layer_1_bias, layer_0_out],
                                      forward_fn=lambda weight_val, bias_val, layer_0_out_val: np.matmul(weight_val, layer_0_out_val) + bias_val,
                                      gradient_fn=lambda grad, value, inputs: [np.matmul(grad, inputs[2].T),
                                                                               np.sum(grad, axis=1, keepdims=True),
                                                                               np.matmul(inputs[0].T, grad)],
                                      neural_network=neural_network)

output_layer = layer_1_multiply_add
loss = ActivationNode(inputs=[output_layer],
                      forward_fn=lambda layer_0_multiply_val: np.mean((layer_0_multiply_val - target) ** 2),
                      gradient_fn=lambda grad, value, inputs: [(2.0 / inputs[0].size) * (inputs[0] - target)],
                      neural_network=neural_network)


num_epochs = 1000
X_train, Y_train = get_train()
X_test, Y_test = get_test()

for epoch in range(num_epochs):
  print("Epoch", epoch)
  total_loss = 0
  correct = 0
  total = 0
  for X, Y in get_minibatches(X_train, Y_train, shuffle=False):
    input_batch = X.T
    target = Y.T
    neural_network.zero_gradients()
    neural_network.forward()
    total_loss += loss.value
    correct += np.sum(np.argmax(output_layer.value, axis=0) == np.argmax(target, axis=0))
    total += target.shape[1]
    neural_network.backward()
    neural_network.update_weights(lr=0.01)
  print("Total training loss:", total_loss)
  print("Training set accuracy: ", correct/total)

  # evaluate on test set
  correct = 0
  total = 0
  for X, Y in get_minibatches(X_test, Y_test, shuffle=False):
    input_batch = X.T
    target = Y.T
    neural_network.zero_gradients()
    neural_network.forward()
    correct += np.sum(np.argmax(output_layer.value, axis=0) == np.argmax(target, axis=0))
    total += target.shape[1]
  print("Testing set accuracy", correct/total)