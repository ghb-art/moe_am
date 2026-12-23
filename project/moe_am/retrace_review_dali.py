"""Time the DALI paper adapter from the same ready-input service boundary."""

from time import perf_counter_ns
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import native_dali_author_80 as author
from . import native_dali_paper_80 as paper
from .cache_followup_queue import checked_outputs


def timed_generation(chat):
    return paper.generation_factory(chat, (
        ("raise ValueError('DALI prefill produced non-finite logits')",
         "raise NonFinitePrefill('DALI prefill produced non-finite logits')"),
        ('\n        tokens.append(int(next_token[0]))\n',
         '\n        tokens.append(int(next_token[0]))\n        first_cpu = last_cpu = perf_counter_ns()\n'),
        ('\n            tokens.append(int(next_token[0]))\n',
         '\n            tokens.append(int(next_token[0]))\n            last_cpu = perf_counter_ns()\n'),
        ('    return tokens, decode_started, finished',
         '    return tokens, decode_started, finished, first_cpu, last_cpu'),
    ))


def engine(run):
    checked_outputs(author.MOUNT, run.cfg['author_sha256'])
    if (author.MOUNT / author.GGUF).stat().st_size != run.cfg['gguf_bytes']:
        raise ValueError('The bound DALI GGUF changed')
    series = SimpleNamespace(previous=SimpleNamespace(load_cohort=lambda _cfg: run.pending))

    def write(path, item):
        if path.stem.isdecimal() and path.parent.name == 'formal':
            run.save(item, None)
        else:
            author.atomic_json(path, item)

    worker = _derive(author.engine, (
        ('    torch.cuda.empty_cache()', '    pipeline = DaliDecode(model, chat, output)\n    torch.cuda.empty_cache()'),
        ("planner='author CUDA greedy assignment'",
         "planner='DALI Algorithm 1 with local CPU, cached GPU and H2D costs'"),
        ('            chat.cache_manager.evicit_cache()',
         '            outer_start = perf_counter_ns()\n            chat.cache_manager.evicit_cache()'),
        ('            chat.cache_manager.init_cache()',
         '            chat.cache_manager.init_cache()\n            reset_done = perf_counter_ns()'),
        ('            begin = perf_counter_ns()\n'
         '            generated, first_decode, done = generate(model, tokenizer, ids, max_new_tokens=maximum,\n'
         '                                                     chunk_prefill_size=512, use_cuda_graph=False, **options)',
         "            try:\n"
         "                with pipeline.request(verify=phase == 'smoke'):\n"
         "                    begin = perf_counter_ns()\n"
         "                    generated, first_decode, done, first_cpu, last_cpu = generate(\n"
         "                        model, tokenizer, ids, max_new_tokens=maximum,\n"
         "                        chunk_prefill_size=512, use_cuda_graph=False, **options)\n"
         "            except NonFinitePrefill:\n"
         "                inspect_prefill(model, chat, tokenizer, ids, maximum, options,\n"
         "                                output / f'{phase}-{index:04d}-prefill-diagnostic.json')\n"
         "                raise\n"
         "            output_ready = perf_counter_ns()\n"
         "            if pipeline.step != len(generated) - 1:\n"
         "                raise ValueError('DALI decode steps differ from generated token count')"),
        ("                        input_ids_sha256=row['input_ids_sha256'], generated_ids=generated,",
         "                        input_ids_sha256=row['input_ids_sha256'], generated_ids=generated,\n"
         "                        routing=dict(pipeline.stats),\n"
         "                        reset_ms=(reset_done - outer_start) / 1e6,\n"
         "                        setup_ms=(begin - outer_start) / 1e6,\n"
         "                        service_ms=(output_ready - outer_start) / 1e6,\n"
         "                        service_ttft_ms=(first_cpu - outer_start) / 1e6,\n"
         "                        ttft_ms=(first_cpu - begin) / 1e6,\n"
         "                        tpot_ms=(last_cpu - first_cpu) / (1e6 * (len(generated)-1))\n"
         "                                if len(generated) > 1 else None,\n"
         "                        drain_ms=(output_ready - done) / 1e6,"),
    ), CONFIG=run.path, series=series, atomic_json=write, publish=lambda *_a, **_k: None,
       DaliDecode=paper.DaliDecode, timed_generation=timed_generation,
       inspect_prefill=paper.inspect_prefill, NonFinitePrefill=paper.NonFinitePrefill)
    worker(run.attempt, run.job['lease_path'])

