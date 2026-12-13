"""Cleanup must only report success once AWS says the endpoint no longer exists."""
import pytest

pytest.importorskip("botocore")
from botocore.exceptions import ClientError  # noqa: E402

from src import cleanup  # noqa: E402


class FakeSageMaker:
    """Endpoint is 'Deleting' for the first `deleting_calls` describes, then gone."""

    def __init__(self, deleting_calls: int):
        self.calls = 0
        self.deleting_calls = deleting_calls

    def describe_endpoint(self, EndpointName):
        self.calls += 1
        if self.calls <= self.deleting_calls:
            return {"EndpointStatus": "Deleting"}
        raise ClientError({"Error": {"Code": "ValidationException",
                                     "Message": f'Could not find endpoint "{EndpointName}".'}},
                          "DescribeEndpoint")


def test_waits_until_endpoint_is_gone(monkeypatch):
    monkeypatch.setattr(cleanup.time, "sleep", lambda s: None)
    sm = FakeSageMaker(deleting_calls=2)
    assert cleanup.verify_endpoints_gone(sm, wait_seconds=60, names={"ep-1"}) == []
    assert sm.calls == 3


def test_reports_endpoint_still_present_after_timeout():
    sm = FakeSageMaker(deleting_calls=10)
    remaining = cleanup.verify_endpoints_gone(sm, wait_seconds=0, names={"ep-1"})
    assert remaining == [{"name": "ep-1", "status": "Deleting"}]
