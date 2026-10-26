import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--targets', type=int, default=512)
    args = parser.parse_args()
    if args.targets < 1:
        parser.error('targets must be positive')
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    original = args.source.read_bytes()
    encoded = tokenizer.encode(original.decode('utf-8'), add_special_tokens=False)
    if len(encoded.ids) < args.targets:
        raise ValueError('source is shorter than requested targets')
    ids = [0, *encoded.ids[:args.targets]]
    data = {
        'tokenizer_sha256': hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        'source': str(args.source),
        'source_sha256': hashlib.sha256(original).hexdigest(),
        'source_tokens': len(encoded.ids),
        'scored_targets': args.targets,
        'bos_id': 0,
        'policy': 'BOS followed by first N source tokens; score every source token; no template, EOS or warmup exclusion',
        'ids': ids,
        'decoded_prefix': tokenizer.decode(ids[1:], skip_special_tokens=False),
    }
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(json.dumps({key: value for key, value in data.items() if key not in {'ids', 'decoded_prefix'}}))


if __name__ == '__main__':
    main()
