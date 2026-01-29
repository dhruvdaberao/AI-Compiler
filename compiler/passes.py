from .graph import Graph, Node
from .backend import compute_node
import numpy as np

def _replace_node(graph: Graph, old_node: Node, new_node: Node):
    """Replaces old_node with new_node in the graph."""
    # Update consumers
    for consumer in old_node.outputs:
        for i, inp in enumerate(consumer.inputs):
            if inp == old_node:
                consumer.inputs[i] = new_node
        new_node.outputs.append(consumer)
    
    # If old_node was an output of the graph, update graph outputs
    if old_node in graph.outputs:
        idx = graph.outputs.index(old_node)
        graph.outputs[idx] = new_node
        
    # Update graph nodes list
    if new_node not in graph.nodes:
        graph.nodes.append(new_node)
    
    # We don't strictly remove old_node from graph.nodes here to avoid list modification issues during iteration,
    # but we should mark it as dead or do a cleanup pass.
    # For simplicity, we just leave it; topological sort will ignore it if it's disconnected from outputs.
    # Ideally, we should remove it.
    if old_node in graph.nodes:
        graph.nodes.remove(old_node)

def constant_folding_pass(graph: Graph):
    """Evaluates subgraphs of constants at compile time."""
    # We must iterate in topological order to fold hierarchically
    sorted_nodes = graph.topological_sort()
    
    # Create a copy since we might modify
    for node in sorted_nodes:
        if node.op_type == "Constant" or node.op_type == "Input":
            continue
            
        # Check if all inputs are constants
        are_all_inputs_const = all(inp.op_type == "Constant" for inp in node.inputs)
        
        if are_all_inputs_const:
            print(f"Folding node: {node.name} ({node.op_type})")
            # Evaluate
            input_vals = [inp.attrs["value"] for inp in node.inputs]
            try:
                result = compute_node(node.op_type, input_vals, node.attrs)
                
                # Create optimization
                new_node = Node(f"Folded_{node.name}", "Constant", attrs={"value": result, "shape": result.shape})
                _replace_node(graph, node, new_node)
            except Exception as e:
                print(f"Failed to fold {node.name}: {e}")

def fusion_pass(graph: Graph):
    """Fuses matched patterns (e.g., MatMul + Add -> Linear)."""
    # Simple strategy: Iterate and look for patterns. 
    # Since we modify the graph, we restart or iterate carefully.
    changed = True
    while changed:
        changed = False
        nodes = list(graph.nodes) # Copy
        for node in nodes:
            # Pattern: MatMul + Add -> Linear
            if node.op_type == "Add":
                # Check inputs
                # We expect one input to be MatMul
                matmul_node = None
                bias_node = None
                
                if node.inputs[0].op_type == "MatMul":
                    matmul_node = node.inputs[0]
                    bias_node = node.inputs[1]
                elif node.inputs[1].op_type == "MatMul":
                    matmul_node = node.inputs[1]
                    bias_node = node.inputs[0]
                
                if matmul_node:
                     # Check if MatMul implies it's only feeding this Add (for safety, though technically we could clone)
                     if len(matmul_node.outputs) == 1 and matmul_node.outputs[0] == node:
                         # Found candidate!
                         print(f"Fusing {matmul_node.name} + {node.name} -> Linear")
                         
                         # Create Linear node
                         # Linear inputs: x, w, b
                         x = matmul_node.inputs[0]
                         w = matmul_node.inputs[1]
                         b = bias_node
                         
                         # Preserve attrs (shape)
                         attrs = node.attrs.copy()
                         new_node = Node(f"Fused_{node.name}", "Linear", inputs=[x, w, b], attrs=attrs)
                         _replace_node(graph, node, new_node)
                         
                         # Brute force cleanup
                         graph.nodes = [n for n in graph.nodes if n != node and n != matmul_node]
                         # _replace_node adds new_node, so keep it.
                         
                         changed = True
                         break # Restart iteration to be safe
