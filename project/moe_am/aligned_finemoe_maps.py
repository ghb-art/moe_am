"""Offline FineMoE map identities and bounded, NumPy-free readback."""

from .aligned_finemoe_archive import INDICES, publish_archive, verify_archive
from .aligned_finemoe import CACHE_HASH, COMMIT, DISTANCE, HISTORY_GENERATION, LAYOUTS, MAP_CAPACITY, SOURCE_HASH
from .common import digest, sha_file


C4_FILE_SHA = '1dffae1f56f4b153a8888d0d27b7aed06ca198a7146eca6331e8c6cb316b1f86'
C4_SHA = '11f42e734fcff57dceb832e9346e31cb0f6d26404d30f9fffcc9ed3ec6294df4'
C4_IDS_SHA = '9c0500922bb76d6d5666f9e71247ca33a35a480e53b974aae502a1e737a96fd5'
# Independently encoded from the frozen C4 prompts with the respective checkpoint tokenizers.
INPUTS = {
    'deepseek': '7af1573fda9edd7a7cb090da90041aef91c4b2551c7440a6cc2637c1a2447fb4',
    'qwen': '356d0cb214d8f820dcbca95c35fc4530672c63723636518b25aa729a0b76dd0d',
}


def identity(family):
    layout = LAYOUTS[family]
    return dict(format_version=1, family=family, author_commit=COMMIT, author_source_sha256=SOURCE_HASH,
                native_sha256=CACHE_HASH, model_index_sha256=INDICES[family],
                history_file_sha256=C4_FILE_SHA, history_sha256=C4_SHA, history_ids_sha256=C4_IDS_SHA,
                history_input_sha256=INPUTS[family], history_requests=64, history_max_tokens=16,
                history_new_tokens=HISTORY_GENERATION, map_observations=64 * (16 + HISTORY_GENERATION - 1),
                prefetch_distance=DISTANCE, map_capacity=MAP_CAPACITY, map_size=MAP_CAPACITY,
                hidden_size=2048, layers=layout.layers, experts=layout.experts, top_k=layout.top_k,
                expert_slots=layout.slots, dropped_updates=0)


def validate_inputs(context, limit):
    if (limit != 16 or digest(context.history) != C4_SHA
            or context.options.get('history_sha256', C4_SHA) != C4_SHA
            or sha_file(context.model_path / 'model.safetensors.index.json') != INDICES[context.family]):
        raise ValueError('FineMoE requires the frozen C4 split, 16-token prefix and model index')


def check_tokens(family, history):
    if digest(history) != INPUTS[family]:
        raise ValueError('The C4 token sequence differs from the pinned model tokenizer')


def verify_maps(family, directory):
    return verify_archive(family, directory, identity(family))


def publish(context, store, frozen):
    return publish_archive(context, store, frozen, identity(context.family))
