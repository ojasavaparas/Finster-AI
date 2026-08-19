import pytest
from rag_tool_server.http_app import create_app

@pytest.fixture
def test_clock():
    t = {"now": 1_000_000.0}
    def now():
        return t["now"]
    def advance(seconds: float):
        t["now"] += seconds
    return now, advance

@pytest.fixture
def app(test_clock):
    now, _adv = test_clock
    return create_app(now_fn=now)
