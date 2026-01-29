from typing import List, Any

class IRInstruction:
    def __init__(self, opcode: str, args: List[str], result: str, attrs: dict = None):
        self.opcode = opcode
        self.args = args # List of register names or temporaries
        self.result = result # Output register name
        self.attrs = attrs or {}

    def __repr__(self):
        args_str = ", ".join(self.args)
        attr_str = f" {self.attrs}" if self.attrs else ""
        return f"{self.result} = {self.opcode}({args_str}){attr_str}"

class IRProgram:
    def __init__(self):
        self.instructions: List[IRInstruction] = []
        self.inputs = []
        self.outputs = []

    def emit(self, instr: IRInstruction):
        self.instructions.append(instr)
    
    def __repr__(self):
        return "\n".join([str(i) for i in self.instructions])
