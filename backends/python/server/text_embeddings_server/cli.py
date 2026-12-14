import sys
import typer

from pathlib import Path
from loguru import logger
from typing import Optional
from enum import Enum

app = typer.Typer()


class Dtype(str, Enum):
    float32 = "float32"
    float16 = "float16"
    bloat16 = "bfloat16"


class OtlpProtocol(str, Enum):
    grpc = "grpc"
    http_proto = "http-proto"


@app.command()
def serve(
    model_path: Path,
    dtype: Dtype = "float32",
    uds_path: Path = "/tmp/text-embeddings-server",
    logger_level: str = "INFO",
    json_output: bool = False,
    otlp_endpoint: Optional[str] = None,
    otlp_service_name: str = "text-embeddings-inference.server",
    otlp_protocol: OtlpProtocol = OtlpProtocol.grpc,
    pool: str = "cls",
    max_input_length: Optional[int] = None,
):
    if max_input_length is not None and max_input_length < 1:
        raise typer.BadParameter("--max-input-length must be at least 1")

    # Remove default handler
    logger.remove()
    logger.add(
        sys.stdout,
        format="{message}",
        filter="text_embeddings_server",
        level=logger_level,
        serialize=json_output,
        backtrace=True,
        diagnose=False,
    )

    # Import here after the logger is added to log potential import exceptions
    from text_embeddings_server import server
    from text_embeddings_server.utils.tracing import setup_tracing

    # Setup OpenTelemetry distributed tracing
    if otlp_endpoint is not None:
        setup_tracing(
            otlp_endpoint=otlp_endpoint,
            otlp_service_name=otlp_service_name,
            otlp_protocol=otlp_protocol.value,
        )

    # Downgrade enum into str for easier management later on
    dtype = None if dtype is None else dtype.value
    server.serve(model_path, dtype, uds_path, pool, max_input_length)


if __name__ == "__main__":
    app()
