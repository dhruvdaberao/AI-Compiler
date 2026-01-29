import numpy as np
import time
import sys
import os

# Add current directory to path so we can import 'compiler' package
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from compiler import graph, ops, example_models, passes, backend, lowering, codegen, utils

def benchmark(name, func, iterations=100):
    start = time.time()
    for _ in range(iterations):
        func()
    end = time.time()
    avg_time = (end - start) / iterations * 1000 # ms
    print(f"[{name}] Avoid Latency: {avg_time:.4f} ms")
    return avg_time

def main():
    print("==================================================")
    print("      AI Compiler Exploration Pipeline           ")
    print("==================================================")
    
    # 1. Model Definition
    print("\n[Phase 1] Model Definition (MLP)")
    g = example_models.build_mlp_model()
    print(f"Graph Created: {len(g.nodes)} nodes")
    # utils.print_graph(g)
    
    # Prepare Input
    input_data = np.random.randn(1, 784).astype(np.float32)
    feed_dict = {"input": input_data}
    
    # 2. Baseline Execution
    print("\n[Phase 2] Baseline Execution")
    try:
        baseline_out = backend.execute_graph(g, feed_dict)
        print("Baseline Output Info:", baseline_out["softmax"].shape)
    except Exception as e:
        print(f"Execution Failed: {e}")
        return

    def run_baseline():
        backend.execute_graph(g, feed_dict)
    
    time_base = benchmark("Baseline", run_baseline)
    
    # 3. Optimization
    print("\n[Phase 3] Graph Optimization")
    print("Applying Constant Folding...")
    passes.constant_folding_pass(g)
    print(f"Nodes after folding: {len(g.nodes)}")
    
    print("Applying Operator Fusion...")
    passes.fusion_pass(g)
    print(f"Nodes after fusion: {len(g.nodes)}")
    
    # utils.print_graph(g)
    
    # 4. Optimized Execution
    print("\n[Phase 4] Optimized Execution")
    try:
        opt_out = backend.execute_graph(g, feed_dict)
        # Check correctness
        diff = np.abs(baseline_out["softmax"] - opt_out["softmax"]).max()
        print(f"Correctness Check (Max Diff): {diff:.6e}")
        if diff > 1e-5:
            print("WARNING: Optimizations changed the result!")
    except Exception as e:
        print(f"Optimized Execution Failed: {e}")
        print("Using baseline time for comparison (Optimization failed).")
        time_opt = time_base # Fallback
        
    if 'time_opt' not in locals():
        def run_opt():
            backend.execute_graph(g, feed_dict)
        
        try:
             time_opt = benchmark("Optimized", run_opt)
        except:
             time_opt = time_base 

    speedup = time_base / time_opt if time_opt > 0 else 0
    print(f"Speedup: {speedup:.2f}x")
    
    # 5. IR Lowering
    print("\n[Phase 5] Lowering to IR")
    ir_prog = lowering.lower_graph_to_ir(g)
    print(f"Generated {len(ir_prog.instructions)} IR instructions")
    # print(ir_prog)
    
    # 6. Code Generation
    print("\n[Phase 6] Code Generation")
    
    cpu_gen = codegen.CPUCodeGen()
    cpu_code = cpu_gen.generate(ir_prog)
    print("--- CPU Pseudo Code Preview (First 15 lines) ---")
    print("\n".join(cpu_code.split("\n")[:15]))
    
    acc_gen = codegen.AcceleratorCodeGen()
    acc_code = acc_gen.generate(ir_prog)
    print("\n--- Accelerator Pseudo Code Preview (First 15 lines) ---")
    print("\n".join(acc_code.split("\n")[:15]))
    
    # Final Summary
    print("\n==================================================")
    print("                 SUMMARY                          ")
    print("==================================================")
    print(f"Original Nodes:  Has Constants separate")
    print(f"Optimized Nodes: {len(g.nodes)}")
    print(f"Baseline Time:   {time_base:.4f} ms")
    print(f"Optimized Time:  {time_opt:.4f} ms")
    print(f"Speedup:         {speedup:.2f}x")
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
