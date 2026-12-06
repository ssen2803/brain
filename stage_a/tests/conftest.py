import pytest

from stage_a import set_precision_policy


@pytest.fixture(autouse=True, scope="session")
def _precision_policy():
    set_precision_policy()
