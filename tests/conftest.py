import functools
import pytest
from voiceguard.config import load_policy
from voiceguard.intents import IntentModel


@functools.lru_cache(maxsize=1)
def _setup():
    p = load_policy()
    return p, IntentModel.train(p.train_path, p.threshold)


@pytest.fixture(scope="session")
def policy():
    return _setup()[0]


@pytest.fixture(scope="session")
def model():
    return _setup()[1]
