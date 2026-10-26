"""Run the pinned, read-only NInfer FP64 test oracle, never a product inference route."""

import argparse
import ast
import hashlib
import importlib
import json
import re
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

PIN = '7c80f1553e41c207eff762073f74822accdc832b'


def load_reference(root):
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != PIN:
        raise ValueError(f'reference must be pinned at {PIN}, got {commit}')
    sys.path.insert(0, str(root))
    reader = importlib.import_module('tools.convert.sources.gguf')
    converter_path = root / 'tools/convert/deepseek_v41.py'
    converter_source = converter_path.read_text(encoding='utf-8')
    definition = next(node for node in ast.parse(converter_source).body
                      if isinstance(node, ast.ClassDef) and node.name == 'GGUFShards')
    namespace = {'np': np, 'Path': Path, 're': re, 'GGUFFile': reader.GGUFFile,
                 'SPLIT_NAME': re.compile(r'(.*)-(\d{5})-of-(\d{5})\.gguf')}
    exec(compile('from __future__ import annotations\n' + ast.get_source_segment(converter_source, definition),
                 str(converter_path), 'exec'), namespace)
    source_path = root / 'tools/reference/deepseek_v41.py'
    source = source_path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    excluded = [node for node in tree.body if isinstance(node, ast.ImportFrom)
                and node.module == 'tools.convert.deepseek_v41']
    if len(excluded) != 1 or [item.name for item in excluded[0].names] != ['GGUFShards']:
        raise ValueError('unexpected reference dependency structure')
    tree.body.remove(excluded[0])
    reference = types.ModuleType('tools.reference.deepseek_v41_audit')
    reference.__package__ = 'tools.reference'
    reference.GGUFShards = namespace['GGUFShards']
    exec(compile(tree, str(source_path), 'exec'), reference.__dict__)
    print(json.dumps({'reference_commit': commit, 'reference_sha256': hashlib.sha256(source.encode()).hexdigest(),
                      'numpy': np.__version__, 'mode': 'unmodified FP64 formulas; converter class isolated to avoid Torch import'}), flush=True)
    return reference, reader


def read_native(path):
    result = {}
    with path.open('rb') as stream:
        header = stream.read(24)
        if len(header) != 24 or header[:8] != b'DS41TRC1':
            raise ValueError('invalid native trace header')
        hidden, branches, layers, vocab = struct.unpack('<4I', header[8:])
        while record := stream.read(16):
            if len(record) != 16:
                raise ValueError('truncated native trace record')
            kind, position, layer, count = struct.unpack('<4I', record)
            if kind not in {1, 2, 3, 4, 5} or count > max(hidden * branches, vocab):
                raise ValueError('invalid native trace record extent')
            payload = stream.read(count * 4)
            if len(payload) != count * 4:
                raise ValueError('truncated native trace payload')
            key = kind, position, layer
            if key in result:
                raise ValueError('duplicate native trace key; replay dumps are not supported')
            result[key] = np.frombuffer(payload, dtype='<f4').astype(np.float64)
    return (hidden, branches, layers, vocab), result


def compare(reference_path, native_path, ids):
    dimensions, native = read_native(native_path)
    hidden, branches, layers, vocab = dimensions
    records = []
    with np.load(reference_path) as reference:
        for layer in range(layers):
            if f'engram-{layer}' in reference:
                actual = np.stack([native[5, position, layer] for position in range(len(ids))])
                ideal = reference[f'engram-{layer}'].reshape(len(ids), branches * hidden).astype(np.float64)
                norms = np.linalg.norm(ideal, axis=1)
                print(json.dumps({'cutpoint': f'engram-{layer}',
                                  'relative_l2': float(np.linalg.norm(actual - ideal) / max(np.linalg.norm(ideal), 1e-300)),
                                  'per_token_relative_l2': (np.linalg.norm(actual - ideal, axis=1) / np.maximum(norms, 1e-300)).tolist(),
                                  'max_abs': float(np.max(np.abs(actual - ideal)))}), flush=True)
            for kind, name in [(1, f'l_out-{layer}'), (4, f'attn_out-{layer}')]:
                actual = np.stack([native[kind, position, layer] for position in range(len(ids))])
                ideal = reference[name].reshape(len(ids), branches * hidden).astype(np.float64)
                if actual.shape != ideal.shape or not np.isfinite(actual).all() or not np.isfinite(ideal).all():
                    raise ValueError(f'nonfinite or mismatched cutpoint {name}')
                error = actual - ideal
                denominator = float(np.linalg.norm(ideal))
                record = {'cutpoint': name, 'relative_l2': float(np.linalg.norm(error)) / max(denominator, 1e-300),
                          'per_token_relative_l2': (np.linalg.norm(error, axis=1) / np.maximum(np.linalg.norm(ideal, axis=1), 1e-300)).tolist(),
                          'per_token_cosine': (np.sum(actual * ideal, axis=1) / np.maximum(np.linalg.norm(actual, axis=1) * np.linalg.norm(ideal, axis=1), 1e-300)).tolist(),
                          'max_abs': float(np.max(np.abs(error))),
                          'cosine': float(np.sum(actual * ideal)) /
                                    max(float(np.linalg.norm(actual)) * denominator, 1e-300)}
                records.append(record)
                print(json.dumps(record), flush=True)
            routes = np.stack([native[3, position, layer] for position in range(len(ids))])
            selected = reference[f'moe_ids-{layer}']
            count = selected.shape[1]
            overlap = [len(set(row[:count].astype(int)) & set(expected)) for row, expected in zip(routes, selected)]
            print(json.dumps({'layer': layer, 'route_slots_equal': int(np.count_nonzero(routes[:, :count] == selected)),
                              'route_slots_total': int(selected.size), 'route_set_overlap': overlap}), flush=True)
        logits = np.stack([native[2, position, 0xffffffff] for position in range(len(ids))])
        ideal_logits = reference['logits']
        if logits.shape != (len(ids), vocab) or not np.isfinite(logits).all():
            raise ValueError('native logit extent or finiteness failed')
        for position in range(len(ids)):
            order = np.argsort(-ideal_logits[position], kind='stable')[:2]
            print(json.dumps({'position': position, 'native_argmax': int(np.argmax(logits[position])),
                              'fp64_argmax': int(order[0]), 'fp64_top2_gap': float(ideal_logits[position, order[0]] - ideal_logits[position, order[1]]),
                              'logit_rmse': float(np.sqrt(np.mean((logits[position] - ideal_logits[position]) ** 2)))}), flush=True)
        for label, values in [('native', logits), ('fp64', ideal_logits)]:
            maximum = values[:-1].max(axis=1)
            losses = maximum + np.log(np.exp(values[:-1] - maximum[:, None]).sum(axis=1)) - values[np.arange(len(ids) - 1), ids[1:]]
            print(json.dumps({'mode': label, 'nll': float(losses.sum()), 'targets': len(losses),
                              'ppl': float(np.exp(losses.mean())), 'losses': losses.tolist()}), flush=True)
    print(json.dumps({'comparison': 'diagnostic only, accumulated pure-FP64 versus BF16 seams; not a numerical acceptance pass',
                      'worst_relative_l2': max(record['relative_l2'] for record in records)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--gguf', type=Path)
    parser.add_argument('--engram', type=Path)
    parser.add_argument('--ids', default='0,671,6102,294,8760,344')
    parser.add_argument('--threads', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--native-trace', type=Path)
    args = parser.parse_args()
    reference, reader = load_reference(args.reference_root)
    if args.preflight:
        return
    ids = [int(value) for value in args.ids.split(',')]
    if not ids or any(value < 0 or value >= 129280 for value in ids):
        parser.error('invalid token IDs')
    if args.native_trace:
        if not args.output:
            parser.error('--output must name an existing FP64 npz for comparison')
        compare(args.output, args.native_trace, ids)
        return
    if not args.gguf or not args.engram or not args.output:
        parser.error('--gguf, --engram and --output are required for a reference run')
    if args.output.exists():
        raise FileExistsError(args.output)
    with reference.GGUFShards(args.gguf) as shards, reader.GGUFFile(args.engram) as table:
        result = reference.forward(shards, table, ids, threads=args.threads)
    np.savez(args.output, **result)
    losses = reference.target_nll(result['logits'], ids)
    print(json.dumps({'fp64_targets': len(losses), 'nll': float(losses.sum()),
                      'ppl': float(np.exp(losses.mean())), 'losses': losses.tolist()}), flush=True)


if __name__ == '__main__':
    main()
