import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from compiler import example_models, passes, backend

def debug():
    print("Building Model...")
    g = example_models.build_mlp_model()
    
    print("Applying Fusion...")
    passes.fusion_pass(g)
    
    print(f"Nodes: {[n.name for n in g.nodes]}")
    sorted_nodes = g.topological_sort()
    print(f"Topo Order: {[n.name for n in sorted_nodes]}")
    
    input_data = np.random.randn(1, 784).astype(np.float32)
    feed_dict = {"input": input_data}
    
    print("Executing...")
    try:
        res = backend.execute_graph(g, feed_dict)
        print("Success!")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug()
