import numpy as np
from typing import List, Dict, Any

def compute_node(op_type: str, inputs: List[np.ndarray], attrs: Dict[str, Any]) -> np.ndarray:
    """Execute a single node operation."""
    if op_type == "Constant":
        return attrs["value"]
    
    if op_type == "Input":
        # Input should be fed in, but for constant folding this shouldn't happen unless specific.
        raise ValueError("Cannot compute Input node without feed_dict")
        
    if op_type == "MatMul":
        return np.matmul(inputs[0], inputs[1])
        
    if op_type == "Add":
        return inputs[0] + inputs[1]
        
    if op_type == "ReLU":
        return np.maximum(inputs[0], 0)
        
    if op_type == "Softmax":
        # Stable softmax
        x = inputs[0]
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)
    
    if op_type == "Linear":
        # Fused MatMul + Add
        # inputs: x, w, b
        return np.matmul(inputs[0], inputs[1]) + inputs[2]
        
    raise NotImplementedError(f"Op {op_type} not implemented in backend")

def execute_graph(graph, feed_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Executes the graph using NumPy backend."""
    # Ensure topo order
    nodes = graph.topological_sort()
    
    # Store intermediate results (Node object -> value)
    values = {}
    
    # Pre-populate inputs
    for inp_node in graph.inputs:
        if inp_node.name not in feed_dict:
            raise ValueError(f"Missing input: {inp_node.name}")
        values[inp_node] = feed_dict[inp_node.name]
        
    for node in nodes:
        if node in values:
            continue
            
        if node.op_type == "Input":
            # Should be already in values
            continue
            
        # Get input values
        try:
            input_vals = [values[inp] for inp in node.inputs]
            res = compute_node(node.op_type, input_vals, node.attrs)
            values[node] = res
        except KeyError as e:
            print(f"FAILED Node: {node.name}")
            print(f"Inputs: {[n.name for n in node.inputs]}")
            print(f"Available: {[n.name for n in values.keys()]}")
            raise KeyError(f"Failed to compute {node.name}, missing input dependency: {e}")
            
    # Return outputs
    results = {}
    for out in graph.outputs:
        results[out.name] = values[out]
        
    return results
