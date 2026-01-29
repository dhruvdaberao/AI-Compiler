from .graph import Graph, Node
from .ir import IRProgram, IRInstruction

class LoweringPass:
    def __init__(self):
        self.node_to_reg = {}
        self.reg_counter = 0

    def get_new_reg(self, name_hint: str = "") -> str:
        r = f"%{self.reg_counter}"
        if name_hint:
            r += f"_{name_hint}"
        self.reg_counter += 1
        return r

    def lower(self, graph: Graph) -> IRProgram:
        program = IRProgram()
        
        # Topological order ensures inputs are ready
        nodes = graph.topological_sort()
        
        # Handle inputs first
        for inp in graph.inputs:
            reg = self.get_new_reg(inp.name)
            self.node_to_reg[inp] = reg
            # Emit ARG instruction for inputs
            instr = IRInstruction("ARG", [], reg, attrs={"name": inp.name, "shape": inp.attrs.get("shape")})
            program.emit(instr)
            program.inputs.append(reg)

        for node in nodes:
            if node in graph.inputs:
                continue
                
            output_reg = self.get_new_reg(node.name)
            self.node_to_reg[node] = output_reg
            
            input_regs = [self.node_to_reg[inp] for inp in node.inputs]
            
            opcode = node.op_type.upper()
            attrs = node.attrs.copy()
            
            # Special handling if needed
            if opcode == "CONSTANT":
                # Ensure value is accessible in codegen? 
                # For IR, we might strictly keep it as metadata or emit a DATA section.
                # Let's keep it in attrs.
                pass
            
            instr = IRInstruction(opcode, input_regs, output_reg, attrs=attrs)
            program.emit(instr)
            
            if node in graph.outputs:
                program.outputs.append(output_reg)
                
        return program

def lower_graph_to_ir(graph: Graph) -> IRProgram:
    pass_instance = LoweringPass()
    return pass_instance.lower(graph)
