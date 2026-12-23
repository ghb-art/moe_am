"""Native prompt and smoke-selection contracts for the v2 study."""


def validate_v2_prompt(row, vocab_size):
    ids=row.get('input_ids')
    if not isinstance(ids,list) or not ids or any(type(i) is not int or not 0<=i<vocab_size for i in ids):
        raise ValueError('Invalid native prompt IDs')
    length=len(ids);original=row.get('original_token_length')
    if type(original) is not int or row.get('truncated_token_length')!=length:
        raise ValueError('Original and actual prompt lengths must be recorded')
    if row.get('dataset')=='gsm8k':
        if not (64<length<=256 and original==length and row.get('truncated') is False):
            raise ValueError('GSM8K must contain the complete input with more than64 tokens')
    elif row.get('dataset')=='c4':
        if not (length==256 and original>=256 and row.get('truncated') is (original>256)):
            raise ValueError('C4 must contain the exact first256 native tokens')
    else:
        raise ValueError('Only v2 GSM8K and C4 requests are allowed')
    return ids


def smoke_rows(rows):
    return [next(r for r in rows if r['dataset']==dataset)
            for dataset in ('gsm8k','c4') if any(r['dataset']==dataset for r in rows)]
