from typing import List, Optional, Any, Dict

class Node:
    def __init__(self, name: str, op_type: str, inputs: List['Node'] = None, attrs: Dict[str, Any] = None):
        self.name = name
        self.op_type = op_type
        self.inputs = inputs or []
        self.outputs: List['Node'] = []
        self.attrs = attrs or {}
        
        # Connect outputs
        for inp in self.inputs:
            inp.outputs.append(self)

    def __repr__(self):
        return f"Node({self.name}, op={self.op_type})"

class Graph:
    def __init__(self, name: str = "model"):
        self.name = name
        self.nodes: List[Node] = []
        self.inputs: List[Node] = []
        self.outputs: List[Node] = []

    def add_node(self, node: Node):
        self.nodes.append(node)
        return node

    def set_inputs(self, inputs: List[Node]):
        self.inputs = inputs

    def set_outputs(self, outputs: List[Node]):
        self.outputs = outputs

    def topological_sort(self) -> List[Node]:
        """Returns nodes in topological order."""
        visited = set()
        topo_order = []

        def visit(n):
            if n in visited:
                return
            visited.add(n)
            for out in n.outputs:
                visit(out)
            # Standard DFS topo sort usually appends after visiting children for reverse post-order
            # But for data flow, we want to visit inputs first.
            # Let's use a standard Kahn's algorithm or simple DFS on inputs.
            pass
        
        # Simple DFS from outputs backwards or inputs forwards?
        # Let's do a visited-set based traversal starting from inputs usually works if connected.
        # Better: Standard visited-based DFS post-order on inputs? No.
        
        # Let's use Kahn's algorithm or simply rely on the fact that we build the graph in order.
        # But for correctness, let's implement a proper sort.
        
        # Only consider nodes that are actually in the graph
        valid_nodes = set(self.nodes)
        
        in_degree = {node: 0 for node in self.nodes}
        for node in self.nodes:
            for out in node.outputs:
                if out in valid_nodes:
                    in_degree[out] = in_degree.get(out, 0) + 1
        
        queue = [n for n in self.nodes if in_degree[n] == 0]
        result = []
        
        while queue:
            node = queue.pop(0)
            result.append(node)
            for out in node.outputs:
                if out in valid_nodes:
                    in_degree[out] -= 1
                    if in_degree[out] == 0:
                        queue.append(out)
                    
        return result

    def __repr__(self):
        return f"Graph({self.name}, nodes={len(self.nodes)})"
