import sys
import os
import unittest
import numpy as np

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from compiler import graph, ops, passes, backend

class TestGhostNodes(unittest.TestCase):
    def test_fusion_removes_nodes_from_execution(self):
        print("\n--- Test Ghost Nodes ---")
        g = graph.Graph("test_fusion")
        x = ops.Input(g, "input", [1, 10])
        w = ops.Constant(g, "w", np.random.randn(10, 10), [10, 10])
        b = ops.Constant(g, "b", np.zeros((10,)), [10])
        
        # MatMul + Add pattern
        mm = ops.MatMul(g, x, w, "mm")
        add = ops.Add(g, mm, b, "add")
        out = ops.ReLU(g, add, "out")
        
        g.set_outputs([out])
        
        print(f"Initial nodes: {[n.name for n in g.nodes]}")
        
        # Run Fusion
        passes.fusion_pass(g)
        
        print(f"Nodes after fusion: {[n.name for n in g.nodes]}")
        
        # Check if 'mm' and 'add' are gone from g.nodes
        self.assertFalse(any(n.name == "mm" for n in g.nodes), "mm should be removed from graph.nodes")
        self.assertFalse(any(n.name == "add" for n in g.nodes), "add should be removed from graph.nodes")
        
        # Run Topological Sort
        sorted_nodes = g.topological_sort()
        sorted_names = [n.name for n in sorted_nodes]
        print(f"Topological sort result: {sorted_names}")
        
        # Verify that 'mm' and 'add' are NOT in the sorted execution list
        if "mm" in sorted_names or "add" in sorted_names:
            print("FAILURE: Ghost nodes found in topological sort!")
        
        self.assertNotIn("mm", sorted_names, "Ghost node 'mm' found in topo sort")
        self.assertNotIn("add", sorted_names, "Ghost node 'add' found in topo sort")

if __name__ == "__main__":
    unittest.main()
