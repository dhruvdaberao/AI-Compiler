from .graph import Graph

def print_graph(graph: Graph):
    """Prints the graph structure."""
    print(f"Graph: {graph.name}")
    print("-" * 20)
    for node in graph.nodes:
        inputs = [i.name for i in node.inputs]
        print(f"[{node.name}] {node.op_type} inputs={inputs} attr={node.attrs}")
    print("-" * 20)
    print(f"Inputs: {[n.name for n in graph.inputs]}")
    print(f"Outputs: {[n.name for n in graph.outputs]}")

