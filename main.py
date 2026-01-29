import sys
import os
import argparse
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from compiler import pipeline

def main():
    print("==================================================")
    print("      AI Compiler Exploration Pipeline (CLI)      ")
    print("==================================================")
    
    # Default input
    data = [np.random.randn() for _ in range(784)]
    
    print("Running Pipeline...")
    res = pipeline.run_pipeline(data)
    
    for log in res.logs:
        print(f">> {log}")
        
    print("\n--- Summary ---")
    print(f"Initial Graph Size: {res.graph_nodes_initial}")
    print(f"Optimized Graph Size: {res.graph_nodes_optimized}")
    print(f"Correctness: {'PASS' if res.is_correct else 'FAIL'}")
    
    if res.is_correct:
         print("\n--- Generated CPU Code (Snippet) ---")
         print("\n".join(res.pseudo_code_cpu.split("\n")[:10]))

if __name__ == "__main__":
    main()
