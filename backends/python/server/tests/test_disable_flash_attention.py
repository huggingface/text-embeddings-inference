import os
import subprocess
import sys


def test_model_factory_imports_without_flash_attention():
    # Exercise package initialization even when another test already imported models.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from text_embeddings_server.models import get_model, FLASH_ATTENTION; "
            "assert not FLASH_ATTENTION",
        ],
        env={**os.environ, "USE_FLASH_ATTENTION": "false"},
        check=True,
    )
