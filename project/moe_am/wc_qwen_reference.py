"""Recreate the ordered Qwen input checks locally without distributing per-request fingerprints."""
import argparse
import json
from pathlib import Path

from .common import digest, sha_file
from .spec import MODEL_ROOT

DEFAULT = MODEL_ROOT / 'Qwen3.6-35B-A3B-995ad96e' / 'tokenizer.json'
TOKENIZER_SHA = '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
ORDERED_SHA = '98fed59219d6dab307e661d2912a3cf6116282ccd88c0dc45af5e4cec94e1b28'


def reference(rows, tokenizer=DEFAULT):
    from tokenizers import Regex, Tokenizer, pre_tokenizers
    if sha_file(tokenizer) != TOKENIZER_SHA:
        raise ValueError('Unexpected Qwen tokenizer')
    model = Tokenizer.from_file(str(tokenizer))
    # Match the Qwen2Tokenizer class used by the run. The tokenizer.json
    # pre-tokenizer alone splits Unicode combining marks differently.
    rule = json.loads(tokenizer.read_bytes())['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
    rule = rule.replace(r'[\p{L}\p{M}]', r'\p{L}').replace(r'\p{M}', '')
    model.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(rule), behavior='isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    output = {r['id']:digest(model.encode(r['prompt'], add_special_tokens=True).ids) for r in rows}
    if len(output) != len(rows) or len(output) != 1600 or digest(list(output.values())) != ORDERED_SHA:
        raise ValueError('Qwen tokenization differs from the frozen WildChat reference')
    return output


def main():
    from .wc_data import MANIFEST, check
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    args = parser.parse_args()
    manifest = args.inputs / 'manifest.json'
    path = args.inputs / 'd3.jsonl'
    if sha_file(manifest) != MANIFEST or sha_file(path) != json.loads(manifest.read_bytes())['sets']['d3']['sha256']:
        raise ValueError('Input checksum mismatch')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    check('d3', rows)
    print('Verified Qwen encodings:', len(reference(rows, args.tokenizer)))


if __name__ == '__main__':
    main()
