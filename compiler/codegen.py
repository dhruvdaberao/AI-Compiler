from .ir import IRProgram, IRInstruction

class CodeGenerator:
    def generate(self, program: IRProgram) -> str:
        raise NotImplementedError

class CPUCodeGen(CodeGenerator):
    def generate(self, program: IRProgram) -> str:
        lines = ["// CPU Code Generation (Scalar C-like)", "#include <math.h>", ""]
        
        # Helper to get shape dims
        def get_dims(shape):
            if not shape: return "M", "N", "K" # Fallback
            if len(shape) == 2: return shape[0], shape[1]
            return shape[0], 1

        for instr in program.instructions:
            lines.append(f"// Op: {instr.opcode} -> {instr.result}")
            
            if instr.opcode == "ARG":
                lines.append(f"float* {instr.result} = load_input(\"{instr.attrs.get('name')}\");")
                
            elif instr.opcode == "MATMUL":
                # Assuming shape is available or using placeholders
                M, N = get_dims(instr.attrs.get("shape"))
                # Need K from inputs... let's assume standard names or placeholders
                lines.append(f"float* {instr.result} = malloc({M} * {N} * sizeof(float));")
                lines.append(f"for (int i = 0; i < {M}; i++) {{")
                lines.append(f"  for (int j = 0; j < {N}; j++) {{")
                lines.append(f"    float sum = 0.0;")
                lines.append(f"    for (int k = 0; k < K_DIM; k++) {{")
                lines.append(f"      sum += {instr.args[0]}[i*K_DIM + k] * {instr.args[1]}[k*{N} + j];")
                lines.append(f"    }}")
                lines.append(f"    {instr.result}[i*{N} + j] = sum;")
                lines.append(f"  }}")
                lines.append(f"}}")
                
            elif instr.opcode == "ADD":
                lines.append(f"// Vector Add (Scalar loop)")
                M, N = get_dims(instr.attrs.get("shape"))
                lines.append(f"float* {instr.result} = malloc({M} * {N} * sizeof(float));")
                lines.append(f"for (int i = 0; i < {M}*{N}; i++) {{")
                lines.append(f"  {instr.result}[i] = {instr.args[0]}[i] + {instr.args[1]}[i];")
                lines.append(f"}}")

            elif instr.opcode == "LINEAR":
                # Fused MatMul + Add
                M, N = get_dims(instr.attrs.get("shape"))
                lines.append(f"// Fused Linear Layer")
                lines.append(f"float* {instr.result} = malloc({M} * {N} * sizeof(float));")
                lines.append(f"for (int i = 0; i < {M}; i++) {{")
                lines.append(f"  for (int j = 0; j < {N}; j++) {{")
                lines.append(f"    float sum = {instr.args[2]}[j]; // Bias load")
                lines.append(f"    for (int k = 0; k < K_DIM; k++) {{")
                lines.append(f"      sum += {instr.args[0]}[i*K_DIM + k] * {instr.args[1]}[k*{N} + j];")
                lines.append(f"    }}")
                lines.append(f"    {instr.result}[i*{N} + j] = sum;")
                lines.append(f"  }}")
                lines.append(f"}}")
                
            elif instr.opcode == "RELU":
                M, N = get_dims(instr.attrs.get("shape"))
                lines.append(f"float* {instr.result} = malloc({M} * {N} * sizeof(float));")
                lines.append(f"for (int i = 0; i < {M}*{N}; i++) {{")
                lines.append(f"  {instr.result}[i] = ({instr.args[0]}[i] > 0) ? {instr.args[0]}[i] : 0;")
                lines.append(f"}}")
                
            else:
                lines.append(f"// Unknown Op: {instr.opcode}")
            
            lines.append("")
            
        return "\n".join(lines)

class AcceleratorCodeGen(CodeGenerator):
    def generate(self, program: IRProgram) -> str:
        lines = ["// Accelerator Code Generation (Vector Intrinsics)", "#include <tpu_ops.h>", ""]
        
        for instr in program.instructions:
            if instr.opcode == "ARG":
                lines.append(f"tensor_t {instr.result} = tpu_load(\"{instr.attrs.get('name')}\");")
                
            elif instr.opcode == "MATMUL":
                lines.append(f"tensor_t {instr.result} = tpu_matmul({instr.args[0]}, {instr.args[1]});")
                
            elif instr.opcode == "ADD":
                lines.append(f"tensor_t {instr.result} = tpu_add({instr.args[0]}, {instr.args[1]});")
                
            elif instr.opcode == "LINEAR":
                lines.append(f"// Fused Linear: MatMul + BiasAdd")
                lines.append(f"tensor_t {instr.result} = tpu_linear({instr.args[0]}, {instr.args[1]}, {instr.args[2]});")
                
            elif instr.opcode == "RELU":
                lines.append(f"tensor_t {instr.result} = tpu_relu({instr.args[0]});")
                
            elif instr.opcode == "SOFTMAX":
                lines.append(f"tensor_t {instr.result} = tpu_softmax({instr.args[0]});")
            
            else:
                lines.append(f"// Fallback to CPU for {instr.opcode}")
                
        return "\n".join(lines)
