import asyncio
from unittest.mock import Mock

from text_embeddings_server.pb import embed_pb2
from text_embeddings_server.server import EmbeddingService


def test_bucket_padding_is_not_returned_to_the_client():
    request = embed_pb2.EmbedRequest(
        input_ids=[1, 2, 3],
        token_type_ids=[0, 0, 0],
        position_ids=[0, 0, 0],
        cu_seq_lengths=[0, 1, 2, 3],
        max_length=1,
    )
    # An HPU bucket rounds three input sequences up to four rows.
    model = Mock()
    model.embed.return_value = [embed_pb2.Embedding(values=[i]) for i in range(4)]
    model.predict.return_value = [embed_pb2.Score(values=[i]) for i in range(4)]
    service = EmbeddingService(model)

    embeddings = asyncio.run(service.Embed(request, None)).embeddings
    scores = asyncio.run(service.Predict(request, None)).scores

    assert list(embeddings) == model.embed.return_value[:3]
    assert list(scores) == model.predict.return_value[:3]
