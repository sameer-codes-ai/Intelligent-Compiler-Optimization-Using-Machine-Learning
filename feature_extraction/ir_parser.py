import re
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class IRParser:
    def __init__(self):
        # Compiled regexes for performance
        self.re_comment = re.compile(r"^\s*;")
        self.re_metadata = re.compile(r"^\s*!")
        self.re_func_def = re.compile(r"^define\s+.*?@.*?\((.*?)\)")
        self.re_global = re.compile(r"^@\w+\s*=")
        self.re_label = re.compile(r"^[-a-zA-Z$._0-9]+:")
        
        # Instruction matching
        self.re_opcode = re.compile(r"^\s*(?:%[-a-zA-Z$._0-9]+\s*=\s*)?([a-z]+)\s+")
        
        self.int_arith_ops = {"add", "sub", "mul", "sdiv", "udiv", "srem", "urem"}
        self.float_arith_ops = {"fadd", "fsub", "fmul", "fdiv", "frem"}
        
    def parse_file(self, filepath: str) -> Dict[str, Any]:
        """Parses an LLVM IR file and returns raw counts for features."""
        
        raw_counts = {
            "num_functions": 0,
            "num_basic_blocks": 0,
            "num_instructions": 0,
            "max_bb_size": 0,
            "num_globals": 0,
            "num_branches": 0,
            "num_cond_branches": 0,
            "num_uncond_branches": 0,
            "num_phi_nodes": 0,
            "num_switch_insts": 0,
            "num_load": 0,
            "num_store": 0,
            "num_alloca": 0,
            "num_call": 0,
            "num_int_arith": 0,
            "num_float_arith": 0,
            "num_icmp": 0,
            "num_fcmp": 0,
            "num_gep": 0,
            "num_bitcast": 0,
            "total_args": 0
        }
        
        in_function = False
        current_bb_size = 0
        
        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.rstrip()
                    if not line:
                        continue
                        
                    if self.re_comment.match(line) or self.re_metadata.match(line):
                        continue
                        
                    # Globals
                    if self.re_global.match(line) and not in_function:
                        raw_counts["num_globals"] += 1
                        continue
                        
                    # Functions
                    func_match = self.re_func_def.match(line)
                    if func_match:
                        in_function = True
                        raw_counts["num_functions"] += 1
                        args_str = func_match.group(1)
                        if args_str and not args_str.isspace():
                            raw_counts["total_args"] += args_str.count(',') + 1
                        current_bb_size = 0  # Start of entry block
                        raw_counts["num_basic_blocks"] += 1 # entry block
                        continue
                        
                    if in_function and line.startswith("}"):
                        in_function = False
                        raw_counts["max_bb_size"] = max(raw_counts["max_bb_size"], current_bb_size)
                        current_bb_size = 0
                        continue
                        
                    if not in_function:
                        continue
                        
                    # Labels (Basic Blocks)
                    if not line.startswith(" ") and not line.startswith("\t"):
                        if self.re_label.match(line):
                            raw_counts["max_bb_size"] = max(raw_counts["max_bb_size"], current_bb_size)
                            current_bb_size = 0
                            raw_counts["num_basic_blocks"] += 1
                        continue
                        
                    # Instructions
                    # If it's indented, it's likely an instruction
                    op_match = self.re_opcode.match(line)
                    if op_match:
                        opcode = op_match.group(1)
                        raw_counts["num_instructions"] += 1
                        current_bb_size += 1
                        
                        if opcode == "br":
                            raw_counts["num_branches"] += 1
                            if " i1 " in line:
                                raw_counts["num_cond_branches"] += 1
                            elif " label " in line:
                                raw_counts["num_uncond_branches"] += 1
                        elif opcode == "phi":
                            raw_counts["num_phi_nodes"] += 1
                        elif opcode == "switch":
                            raw_counts["num_switch_insts"] += 1
                        elif opcode == "load":
                            raw_counts["num_load"] += 1
                        elif opcode == "store":
                            raw_counts["num_store"] += 1
                        elif opcode == "alloca":
                            raw_counts["num_alloca"] += 1
                        elif opcode == "call":
                            raw_counts["num_call"] += 1
                        elif opcode in self.int_arith_ops:
                            raw_counts["num_int_arith"] += 1
                        elif opcode in self.float_arith_ops:
                            raw_counts["num_float_arith"] += 1
                        elif opcode == "icmp":
                            raw_counts["num_icmp"] += 1
                        elif opcode == "fcmp":
                            raw_counts["num_fcmp"] += 1
                        elif opcode == "getelementptr":
                            raw_counts["num_gep"] += 1
                        elif opcode == "bitcast":
                            raw_counts["num_bitcast"] += 1
                            
        except Exception as e:
            logger.error(f"Error parsing file {filepath}: {e}")
            raise
            
        return raw_counts
