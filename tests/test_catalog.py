from nsengine import catalog
from nsengine.cli import recommend

HW = {"memory": {"total_mb": 8192, "available_mb": 4000, "bandwidth_gbps": 25.6}, "cpu_effective_gbps": None,
      "gpus": [{"id": "Vulkan1", "name": "Radeon RX 5500M", "integrated": False, "free_mb": 3446, "backend": "Vulkan",
                "bandwidth_gbps": 224, "bandwidth_from": "spec"}]}
DENSE = {"params": 4.2e9, "kv_per_token": 32768, "n_vocab": 248320, "n_embd": 2560, "lookup_share": 0.0, "lookup_params": 0}


def test_quant_names_from_file_names():
    q = lambda f: catalog.QUANT.search(f).group(1)
    assert q("Qwen3.5-4B-Q4_K_M.gguf") == "Q4_K_M"
    assert q("Qwen3.5-4B-UD-Q3_K_XL.gguf") == "UD-Q3_K_XL"
    assert q("BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf") == "BF16"
    assert q("x-IQ4_XS.gguf") == "IQ4_XS" and q("x-Q4_0.gguf") == "Q4_0"
    assert catalog.SKIP.search("MTP/mtp-gemma-4-12b-it-F16.gguf") and catalog.SKIP.search("mmproj-F16.gguf")
    assert not catalog.SKIP.search("gemma-4-12b-it-Q4_K_M.gguf")


def test_measured_speeds_on_this_laptop_are_reproduced():
    """Qwen3.5-4B on the RX 5500M: Q4_K_S wrote about 42 tokens/s, Q3_K_M 35, both fully on the GPU."""
    ks = catalog.fit(DENSE, "Q4_K_S", 2_590_000_000, HW, 8192, 5000)
    k3 = catalog.fit(DENSE, "Q3_K_M", 2_293_000_000, HW, 8192, 5000)
    assert ks["where"] == "Vulkan1" and 37 < ks["tps"] < 46
    assert k3["where"] == "Vulkan1" and k3["tps"] < ks["tps"]


def test_too_big_for_the_gpu_is_split_and_slower():
    q8 = catalog.fit(DENSE, "Q8_0", 4_480_000_000, HW, 8192, 5000)
    assert q8["where"] == "Vulkan1 + CPU" and 0 < q8["gpu_share"] < 1 and q8["tps"] < 15


def test_mixture_of_experts_puts_experts_on_the_cpu_first():
    moe = {**DENSE, "params": 35e9, "experts": 256, "experts_used": 8, "expert_share": 0.9}
    r = catalog.fit(moe, "Q2_K", 12_000_000_000, {**HW, "memory": {**HW["memory"], "total_mb": 32768}}, 8192, 26000)
    assert r and r["where"] == "Vulkan1 + CPU" and r["tps"] > 5  # only 8 of 256 experts are read per token


def test_cpu_only_and_not_fitting_at_all():
    no_gpu = {**HW, "gpus": []}
    assert catalog.fit(DENSE, "Q4_K_M", 2_740_000_000, no_gpu, 8192, 5000)["where"] == "CPU"
    assert catalog.fit(DENSE, "BF16", 8_400_000_000, no_gpu, 8192, 5000) is None


def test_quality_guide():
    assert catalog.quality(4e9, 4.9, None, None, 0) > catalog.quality(2e9, 8.5, None, None, 0)  # bigger at 4 bits beats smaller at 8
    assert catalog.quality(9e9, 2.9, None, None, 0) < catalog.quality(4e9, 4.9, None, None, 0)  # but not at 3 bits
    assert catalog.quality_bits("Q4_0", 4.9) < catalog.quality_bits("Q4_K_S", 4.9)


def test_recommend_prefers_a_much_faster_quant_of_the_same_model():
    rows = [{"repo": "a", "quant": "Q5_K_S", "quality": 4.19, "tps": 21, "fast_enough": True},
            {"repo": "a", "quant": "Q4_K_S", "quality": 4.11, "tps": 41, "fast_enough": True},
            {"repo": "b", "quant": "Q4_K_M", "quality": 3.0, "tps": 90, "fast_enough": True}]
    assert recommend(rows)["quant"] == "Q4_K_S"
    assert recommend([{**r, "fast_enough": False} for r in rows]) is None
