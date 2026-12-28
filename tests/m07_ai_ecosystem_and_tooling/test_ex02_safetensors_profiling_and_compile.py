import json
import torch
import torch.nn as nn

from exercises.m07_ai_ecosystem_and_tooling.ex02_safetensors_profiling_and_compile import (
    load_sharded_safetensors,
    profile_model_cpu,
    save_and_inspect_safetensors,
    save_sharded_safetensors,
)


def test_safetensors_inspect_and_sharding(tmp_path):
    state = {
        "layer0.weight": torch.randn(16, 16, dtype=torch.float32),  # 1024 bytes
        "layer1.weight": torch.randn(16, 16, dtype=torch.float32),  # 1024 bytes
        "head.weight": torch.randn(8, 16, dtype=torch.float32),     # 512 bytes
    }
    single_file = tmp_path / "model.safetensors"
    meta = save_and_inspect_safetensors(state, single_file)
    assert meta["layer0.weight"][0] == (16, 16)
    assert "float32" in meta["layer0.weight"][1].lower()

    shard_dir = tmp_path / "sharded"
    # Max 1500 bytes per shard -> layer0 (1024) in shard 1, layer1 (1024) + head (512) -> exceeds 1500 -> 3 shards!
    index_path = save_sharded_safetensors(state, shard_dir, max_shard_bytes=1500)
    assert index_path.name == "model.safetensors.index.json" and index_path.exists()

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    assert index_data["metadata"]["total_size"] == 1024 + 1024 + 512
    assert len(set(index_data["weight_map"].values())) >= 2

    loaded = load_sharded_safetensors(index_path)
    assert set(loaded.keys()) == set(state.keys())
    for k in state:
        torch.testing.assert_close(loaded[k], state[k], msg=f"Sharded reload mismatch for {k}")


def test_profile_model_cpu():
    model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
    x = torch.randn(8, 64)

    def run():
        y = model(x)
        y.sum().backward()

    events = profile_model_cpu(run, top_k=5)
    assert 1 <= len(events) <= 5
    times = [t for _, t in events]
    assert times == sorted(times, reverse=True), "Profiler events must be sorted descending by cpu_time_total"
    assert all(isinstance(name, str) and t >= 0.0 for name, t in events)
