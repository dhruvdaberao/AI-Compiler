from .graph import Graph
from . import ops
import numpy as np

def build_mlp_model() -> Graph:
    g = Graph("simple_mlp")
    
    # Input
    x = ops.Input(g, "input", [1, 784])
    
    # Layer 1 (Hidden)
    w1 = ops.Constant(g, "w1", np.random.randn(784, 128) * 0.01, [784, 128])
    b1 = ops.Constant(g, "b1", np.zeros((128,)), [128])
    
    mm1 = ops.MatMul(g, x, w1, "mm1")
    add1 = ops.Add(g, mm1, b1, "add1")
    relu1 = ops.ReLU(g, add1, "relu1")
    
    # Layer 2 (Output)
    w2 = ops.Constant(g, "w2", np.random.randn(128, 10) * 0.01, [128, 10])
    b2 = ops.Constant(g, "b2", np.zeros((10,)), [10])
    
    mm2 = ops.MatMul(g, relu1, w2, "mm2")
    add2 = ops.Add(g, mm2, b2, "add2")
    softmax = ops.Softmax(g, add2, "softmax")
    
    g.set_outputs([softmax])
    
    return g
