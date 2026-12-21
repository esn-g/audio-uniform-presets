"""MultiDeviceFe: shard/reassemble order, OOM chunk halving, device resolution (CPU only)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from qdexplore.evaluation.multi_device import MultiDeviceFe, resolve_fe_devices  # noqa: E402


class FakeFe(torch.nn.Module):
    """Embeds row r as [sum(row), tag]; raises CUDA OOM while chunk > oom_above."""

    out_features = 2

    def __init__(self, tag: float, chunk: int = 4, oom_above: int | None = None):
        super().__init__()
        self.tag = tag
        self._forward_chunk_size = chunk
        self._empty_cache = True
        self.oom_above = oom_above
        self.rows_seen = 0

    def forward(self, audio):
        if self.oom_above is not None and self._forward_chunk_size > self.oom_above:
            raise torch.cuda.OutOfMemoryError("fake")
        self.rows_seen += audio.shape[0]
        tag = torch.full((audio.shape[0], 1), self.tag)
        return torch.cat([audio.sum(dim=1, keepdim=True), tag], dim=1)


@pytest.mark.parametrize("n", [1, 3, 8, 17])
def test_rows_come_back_in_order(n):
    replicas = [FakeFe(float(i)) for i in range(4)]
    fe = MultiDeviceFe(replicas, ["cpu"] * 4)
    audio = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 5)
    out = fe(audio)
    assert out.shape == (n, 2)
    torch.testing.assert_close(out[:, 0], audio.sum(dim=1))
    # contiguous shards: replica tags never decrease along the rows
    assert torch.all(out[1:, 1] >= out[:-1, 1])
    assert sum(r.rows_seen for r in replicas) == n
    assert all(r._empty_cache is False for r in replicas)


def test_oom_halves_chunk_and_retries():
    replicas = [FakeFe(0.0, chunk=64, oom_above=10), FakeFe(1.0, chunk=64)]
    fe = MultiDeviceFe(replicas, ["cpu", "cpu"])
    with pytest.warns(UserWarning, match="OOM"):
        out = fe(torch.ones(6, 3))
    assert out.shape == (6, 2)
    assert replicas[0]._forward_chunk_size == 8
    assert replicas[1]._forward_chunk_size == 64
    assert fe.preferred_batch_size == 72


def test_resolve_devices():
    assert resolve_fe_devices(None, "cpu") == ["cpu"]
    assert resolve_fe_devices("main", "cuda:0") == ["cuda:0"]
    assert resolve_fe_devices("cpu,cpu", "cuda:0") == ["cpu", "cpu"]
    if not torch.cuda.is_available():
        assert resolve_fe_devices("auto", "cpu") == ["cpu"]
        with pytest.warns(UserWarning, match="dropping"):
            assert resolve_fe_devices("0,1", "cpu") == ["cpu"]
