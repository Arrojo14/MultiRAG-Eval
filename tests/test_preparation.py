"""Tests for the pool that sends the paid requests of `prepare`."""

import threading

import pytest

from multirag_eval.preparation import send_in_pool


def test_every_result_is_committed_once() -> None:
    """Without a failure each item's result reaches `commit`."""
    committed: dict[int, int] = {}

    send_in_pool(range(20), lambda n: n * n, committed.__setitem__)

    assert committed == {n: n * n for n in range(20)}


def test_results_completed_before_a_failure_are_committed_before_it_is_raised() -> None:
    """A paid result that finished is kept even though another request failed."""
    finished = threading.Event()
    committed: dict[int, str] = {}

    def request(n: int) -> str:
        if n == 0:
            finished.wait(timeout=5)
            raise RuntimeError("request 0 failed")
        if n == 1:
            finished.set()
        return f"vector {n}"

    with pytest.raises(RuntimeError, match="request 0 failed"):
        send_in_pool([0, 1], request, committed.__setitem__)

    assert committed == {1: "vector 1"}
