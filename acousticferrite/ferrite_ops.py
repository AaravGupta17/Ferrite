"""
The set of ONNX operators Ferrite's importer can map to a kernel.

Transcribed from the strcmp table in ``importer/onnx.c``. Kept here as a
single source of truth so an export can be checked mechanically instead of
by reading the importer and hoping. If the importer gains an op, add it
here in the same commit.
"""

# Every op with an entry in importer/onnx.c's onnx_op_from_string().
SUPPORTED = frozenset({
    "MatMul", "Gemm", "Relu", "Softmax", "Conv", "BatchNormalization",
    "Add", "Flatten", "Sub", "Mul", "Div", "Neg", "Exp", "Log", "Pow",
    "Sigmoid", "Tanh", "Gelu", "LeakyRelu", "Elu", "Swish", "Transpose",
    "MaxPool", "AveragePool", "LayerNormalization", "GroupNormalization",
})

# Ops the reference AcousticLeakNet needs that Ferrite does not have. Listed
# so the failure message can say *why* a graph was rejected rather than just
# naming the op.
KNOWN_MISSING = {
    "Concat":            "no kernel; concatenation must happen outside the graph",
    "Slice":             "no kernel; split channels before the graph instead",
    "ReduceMean":        "no kernel; use AveragePool with kernel_shape == length",
    "ReduceMax":         "no kernel; use MaxPool with kernel_shape == length",
    "GlobalAveragePool": "no kernel; use AveragePool with kernel_shape == length",
    "ReduceSum":         "no kernel",
    "Unsqueeze":         "no kernel; avoid rank changes mid-graph",
    "Squeeze":           "no kernel; avoid rank changes mid-graph",
    "Reshape":           "no kernel; Flatten is supported, Reshape is not",
    "Gather":            "no kernel; indexing must happen outside the graph",
    "Softplus":          "no kernel; apply it to the output on the host",
    "Erf":               "no kernel; export at opset>=20 so GELU stays fused",
    "Sqrt":              "no kernel; export at opset>=17 so LayerNorm stays fused",
    "Constant":          "folded away by do_constant_folding=True; should not survive",
    "MultiHeadAttention": "refused by the importer: the com.microsoft op's "
                          "inputs (query, key, value, bias, ...) do not match "
                          "Ferrite's kernel (x, Wq, Wk, Wv, Wo)",
}

# Attributes importer/onnx.c parses for Conv. `dilations` and `group` are NOT
# read, so a graph using either would be silently mis-executed rather than
# rejected -- which is worse than an error. Checked explicitly on export.
CONV_UNREAD_ATTRS = ("dilations", "group")


def check_graph(graph):
    """Return (ok, list_of_problem_strings) for an onnx.GraphProto."""
    problems = []
    for node in graph.node:
        if node.op_type in SUPPORTED:
            continue
        why = KNOWN_MISSING.get(node.op_type, "no kernel in importer/onnx.c")
        problems.append(f"unsupported op {node.op_type!r} ({node.name or '?'}): {why}")

    for node in graph.node:
        if node.op_type != "Conv":
            continue
        for attr in node.attribute:
            if attr.name == "dilations" and any(d != 1 for d in attr.ints):
                problems.append(
                    f"Conv {node.name!r} uses dilations={list(attr.ints)}; the "
                    "importer does not read this attribute and would execute "
                    "the node as if dilation were 1")
            if attr.name == "group" and attr.i != 1:
                problems.append(
                    f"Conv {node.name!r} uses group={attr.i}; the importer does "
                    "not read this attribute and would execute the node as a "
                    "dense convolution")

    if len(graph.input) != 1:
        problems.append(
            f"graph has {len(graph.input)} inputs; FEMD stores exactly one "
            "(fe_model_save takes a single in_tidx)")
    if len(graph.output) != 1:
        problems.append(
            f"graph has {len(graph.output)} outputs; FEMD stores exactly one "
            "(fe_model_save takes a single out_tidx)")

    return (not problems), problems
