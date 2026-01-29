from .graph import Node, Graph
from typing import Optional

def Input(graph: Graph, name: str, shape: list) -> Node:
    node = Node(name, "Input", attrs={"shape": shape})
    graph.add_node(node)
    graph.inputs.append(node)
    return node

def Constant(graph: Graph, name: str, value, shape: list) -> Node:
    """Represents a constant weight/bias."""
    node = Node(name, "Constant", attrs={"value": value, "shape": shape})
    graph.add_node(node)
    return node

def MatMul(graph: Graph, a: Node, b: Node, name: str = None) -> Node:
    name = name or f"MatMul_{len(graph.nodes)}"
    attrs = {}
    if "shape" in a.attrs and "shape" in b.attrs:
        # Assuming [M, K] x [K, N] -> [M, N]
        attrs["shape"] = [a.attrs["shape"][0], b.attrs["shape"][1]]
        
    node = Node(name, "MatMul", inputs=[a, b], attrs=attrs)
    graph.add_node(node)
    return node

def Add(graph: Graph, a: Node, b: Node, name: str = None) -> Node:
    name = name or f"Add_{len(graph.nodes)}"
    attrs = {}
    if "shape" in a.attrs:
        attrs["shape"] = a.attrs["shape"]
    node = Node(name, "Add", inputs=[a, b], attrs=attrs)
    graph.add_node(node)
    return node

def ReLU(graph: Graph, x: Node, name: str = None) -> Node:
    name = name or f"ReLU_{len(graph.nodes)}"
    attrs = {}
    if "shape" in x.attrs:
        attrs["shape"] = x.attrs["shape"]
    node = Node(name, "ReLU", inputs=[x], attrs=attrs)
    graph.add_node(node)
    return node

def Softmax(graph: Graph, x: Node, name: str = None) -> Node:
    name = name or f"Softmax_{len(graph.nodes)}"
    attrs = {}
    if "shape" in x.attrs:
        attrs["shape"] = x.attrs["shape"]
    node = Node(name, "Softmax", inputs=[x], attrs=attrs)
    graph.add_node(node)
    return node
