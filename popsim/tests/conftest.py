import sys
from pathlib import Path

import jax
import pytest
from loguru import logger

logger.remove()
logger.add(sys.stderr, colorize=True)

TESTS_DIR = Path(__file__).parent


@pytest.fixture(autouse=True, scope="module")
def clear_jax_caches_after_module():
    """Drop the compiled functions JAX caches once the tests of a module have run.

    Every cached compiled function holds memory mappings of its machine code.
    One process over the whole suite on a CPU node reaches the limit of the kernel on mappings,
    and the compiler then fails with "Cannot allocate memory".
    """
    yield
    jax.clear_caches()


@pytest.fixture
def output_dir(request: pytest.FixtureRequest) -> Path:
    """Directory for the outputs of a test, test_outputs/<test file under tests>/<class>/<method>"""
    test_file_under_tests = request.path.relative_to(TESTS_DIR).with_suffix("")
    class_dirs = [request.cls.__name__] if request.cls is not None else []
    test_output_dir = TESTS_DIR.joinpath("test_outputs", test_file_under_tests, *class_dirs, request.node.originalname)
    test_output_dir.mkdir(parents=True, exist_ok=True)
    return test_output_dir
