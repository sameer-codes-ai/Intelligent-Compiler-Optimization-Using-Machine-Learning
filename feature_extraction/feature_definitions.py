from dataclasses import dataclass
from enum import Enum
from typing import List


class FeatureCategory(Enum):
    STRUCTURAL = "structural"
    CONTROL_FLOW = "control_flow"
    INSTRUCTION_MIX = "instruction_mix"
    DERIVED = "derived"


@dataclass
class FeatureDefinition:
    name: str
    category: FeatureCategory
    description: str
    computation: str  # How it's computed


ALL_FEATURES: List[FeatureDefinition] = [
    # Structural
    FeatureDefinition("num_functions", FeatureCategory.STRUCTURAL, "Total function definitions", "Count 'define' keywords"),
    FeatureDefinition("num_basic_blocks", FeatureCategory.STRUCTURAL, "Total basic blocks", "Count labels"),
    FeatureDefinition("num_instructions", FeatureCategory.STRUCTURAL, "Total instructions", "Count non-empty indented lines that are not comments"),
    FeatureDefinition("avg_bb_size", FeatureCategory.STRUCTURAL, "Mean instructions per basic block", "num_instructions / num_basic_blocks"),
    FeatureDefinition("max_bb_size", FeatureCategory.STRUCTURAL, "Maximum basic block size", "Max of instructions in all basic blocks"),
    FeatureDefinition("num_globals", FeatureCategory.STRUCTURAL, "Global variable count", "Count '@' assignments outside functions"),
    
    # Control Flow
    FeatureDefinition("num_branches", FeatureCategory.CONTROL_FLOW, "Total branch instructions", "Count 'br '"),
    FeatureDefinition("num_cond_branches", FeatureCategory.CONTROL_FLOW, "Conditional branches", "Count 'br i1'"),
    FeatureDefinition("num_uncond_branches", FeatureCategory.CONTROL_FLOW, "Unconditional branches", "Count 'br label'"),
    FeatureDefinition("num_phi_nodes", FeatureCategory.CONTROL_FLOW, "PHI nodes", "Count 'phi '"),
    FeatureDefinition("num_switch_insts", FeatureCategory.CONTROL_FLOW, "Switch instructions", "Count 'switch '"),
    
    # Instruction Mix
    FeatureDefinition("num_load", FeatureCategory.INSTRUCTION_MIX, "Load instructions", "Count 'load '"),
    FeatureDefinition("num_store", FeatureCategory.INSTRUCTION_MIX, "Store instructions", "Count 'store '"),
    FeatureDefinition("num_alloca", FeatureCategory.INSTRUCTION_MIX, "Alloca instructions", "Count 'alloca '"),
    FeatureDefinition("num_call", FeatureCategory.INSTRUCTION_MIX, "Call instructions", "Count 'call '"),
    FeatureDefinition("num_int_arith", FeatureCategory.INSTRUCTION_MIX, "Integer arithmetic", "Count add, sub, mul, sdiv, udiv, srem, urem"),
    FeatureDefinition("num_float_arith", FeatureCategory.INSTRUCTION_MIX, "Floating-point arithmetic", "Count fadd, fsub, fmul, fdiv, frem"),
    FeatureDefinition("num_icmp", FeatureCategory.INSTRUCTION_MIX, "Integer comparisons", "Count 'icmp '"),
    FeatureDefinition("num_fcmp", FeatureCategory.INSTRUCTION_MIX, "Float comparisons", "Count 'fcmp '"),
    FeatureDefinition("num_gep", FeatureCategory.INSTRUCTION_MIX, "Getelementptr instructions", "Count 'getelementptr '"),
    FeatureDefinition("num_bitcast", FeatureCategory.INSTRUCTION_MIX, "Bitcast instructions", "Count 'bitcast '"),
    
    # Derived
    FeatureDefinition("branch_density", FeatureCategory.DERIVED, "Branches per instruction", "num_branches / num_instructions"),
    FeatureDefinition("memory_density", FeatureCategory.DERIVED, "Memory ops per instruction", "(num_load + num_store) / num_instructions"),
    FeatureDefinition("arith_density", FeatureCategory.DERIVED, "Arithmetic per instruction", "(num_int_arith + num_float_arith) / num_instructions"),
    FeatureDefinition("avg_args_per_func", FeatureCategory.DERIVED, "Mean function argument count", "Total args / num_functions"),
    FeatureDefinition("inst_per_func", FeatureCategory.DERIVED, "Instructions per function", "num_instructions / num_functions"),
]

FEATURE_NAMES = tuple(feature.name for feature in ALL_FEATURES)
