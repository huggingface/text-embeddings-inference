from pathlib import Path
from runpy import run_path

import pytest
import torch

from text_embeddings_server.pb.embed_pb2 import EmbedRequest


# Load the batch types without importing the accelerator kernels in models/__init__.py.
batch_types = run_path(
    str(Path(__file__).parents[1] / "text_embeddings_server/models/types.py")
)


@pytest.mark.parametrize("batch_type", ["PaddedBatch", "FlashBatch"])
def test_max_input_length_applies_to_longest_sequence(batch_type):
    request = EmbedRequest(
        input_ids=[1, 2, 3],
        token_type_ids=[0, 0, 0],
        position_ids=[0, 1, 0],
        cu_seq_lengths=[0, 2, 3],
        max_length=2,
    )
    from_pb = batch_types[batch_type].from_pb
    device = torch.device("cpu")

    # Three packed tokens are fine when the longest sequence has two.
    assert len(from_pb(request, device, max_input_length=2)) == 2
    with pytest.raises(RuntimeError, match="input length exceeds"):
        from_pb(request, device, max_input_length=1)
