"""Checkpoint bytes, logical value views, and source-format interpretation.

logical owns source values and row/axis transforms; safetensors owns local file
access; compressed_tensors interprets the current FP8/NVFP4 checkpoint encoding.
User sources can construct LogicalSource without using either checkpoint reader.
gguf_file reads bounded, exact GGUF rows and external extents for the isolated
DeepSeek port; gguf keeps the existing dequantized Qwen source route unchanged.
"""
