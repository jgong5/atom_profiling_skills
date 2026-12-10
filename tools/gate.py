"""The gate: the whole test suite."""

import sys

import pytest

sys.exit(pytest.main(["tests", "-q"]))
