import numpy as np
import time
from . import graph, ops, example_models, passes, backend, lowering, codegen

class PipelineResult:
    def __init__(self):
        self.graph_nodes_initial = 0
        self.graph_nodes_optimized = 0
        self.baseline_output = None
        self.optimized_output = None
        self.pseudo_code_cpu = ""
        self.pseudo_code_accel = ""
        self.is_correct = False
        self.logs = []

    def log(self, msg):
        self.logs.append(msg)

def run_pipeline(input_vector: list) -> PipelineResult:
    result = PipelineResult()
    result.log("Initializing Pipeline...")
    
    # 1. Build Model
    g = example_models.build_mlp_model()
    result.graph_nodes_initial = len(g.nodes)
    result.log(f"Model Built. Nodes: {len(g.nodes)}")
    
    # 2. Prepare Input
    # Expect input_vector to be list of floats. Target shape [1, 784]
    # We will pad or truncate to match 784 for the demo model
    data = np.zeros((1, 784), dtype=np.float32)
    user_data = np.array(input_vector, dtype=np.float32).flatten()
    length = min(len(user_data), 784)
    data[0, :length] = user_data[:length]
    
    feed_dict = {"input": data}
    
    # 3. Baseline Execution
    result.log("Running Baseline Execution...")
    try:
        baseline_out = backend.execute_graph(g, feed_dict)
        result.baseline_output = baseline_out["softmax"].tolist()
        result.log("Baseline Execution Successful.")
    except Exception as e:
        result.log(f"Baseline Failed: {e}")
        return result
        
    # 4. Optimization
    result.log("Running Optimizations (Folding & Fusion)...")
    passes.constant_folding_pass(g)
    passes.fusion_pass(g)
    result.graph_nodes_optimized = len(g.nodes)
    result.log(f"Optimized. Nodes: {len(g.nodes)}")
    
    # 5. Optimized Execution
    result.log("Running Optimized Execution...")
    try:
        opt_out = backend.execute_graph(g, feed_dict)
        result.optimized_output = opt_out["softmax"].tolist()
        
        # Verify
        diff = np.abs(np.array(result.baseline_output) - np.array(result.optimized_output)).max()
        result.is_correct = diff < 1e-3
        result.log(f"Correctness Check: Max Diff = {diff:.6e} -> {'PASS' if result.is_correct else 'FAIL'}")
        
    except Exception as e:
        result.log(f"Optimized Execution Failed: {e}")
        result.is_correct = False
        
    # 6. Codegen
    result.log("generating IR and Code...")
    try:
        ir_prog = lowering.lower_graph_to_ir(g)
        
        cpu_gen = codegen.CPUCodeGen()
        result.pseudo_code_cpu = cpu_gen.generate(ir_prog)
        
        acc_gen = codegen.AcceleratorCodeGen()
        result.pseudo_code_accel = acc_gen.generate(ir_prog)
    except Exception as e:
        result.log(f"Codegen Failed: {e}")
        
    return result
