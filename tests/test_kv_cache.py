import pytest
import torch

from cs336_basics.models.transformers import TransformerLM


@pytest.mark.parametrize("explicit_positions", [False, True])
@torch.inference_mode()
def test_cached_chunks_match_full_forward(explicit_positions):
    torch.manual_seed(42)
    config = dict(vocab_size=53, context_length=16, num_layers=2, d_model=32, num_heads=4, d_ff=64)
    reference = TransformerLM(**config)
    cached = TransformerLM(**config, use_cache=True)
    cached.load_state_dict(reference.state_dict())
    tokens = torch.randint(53, (2, 8))
    positions = torch.arange(8) + torch.tensor([[0], [3]]) if explicit_positions else None
    expected = reference(tokens, positions)
    for start, end in [(0, 4), (4, 5), (5, 8)]:
        chunk_positions = positions[:, start:end] if explicit_positions else None
        actual = cached(tokens[:, start:end], chunk_positions)
        torch.testing.assert_close(actual, expected[:, start:end])
