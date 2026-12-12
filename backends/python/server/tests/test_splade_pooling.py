import runpy
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_splade_preserves_small_positive_weights(dtype):
    # Load the pooling implementation independently of optional model kernels.
    source = Path(__file__).parents[1] / "text_embeddings_server/models/pooling.py"
    pooling = runpy.run_path(str(source))["SpladePooling"]()
    logits = torch.tensor([[[0.0001, -1.0], [1.0, 2.0]]], dtype=dtype)
    mask = torch.tensor([[1, 0]])

    result = pooling.forward((logits,), mask)

    expected = logits[:, 0].double().relu().log1p().to(dtype)
    torch.testing.assert_close(result, expected, rtol=0.01, atol=0)
