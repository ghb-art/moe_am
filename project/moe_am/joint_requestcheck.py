"""Validate a user common JSONL using only the replacement tokenizer set."""
from . import requestcheck
from .joint_prompts import _load_tokenizers


def main():
    previous=requestcheck._load_tokenizers
    try:
        requestcheck._load_tokenizers=_load_tokenizers
        requestcheck.main()
    finally:
        requestcheck._load_tokenizers=previous


if __name__=='__main__':main()
