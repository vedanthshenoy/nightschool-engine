import json

from nsengine import calib, llama

DEVICES = """ggml_vulkan: Found 2 Vulkan devices:
Available devices:
  Vulkan0: AMD Radeon(TM) Graphics (4016 MiB, 3815 MiB free)
  Vulkan1: Radeon RX 5500M (4080 MiB, 3446 MiB free)
  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)
"""


def test_devices_and_integrated_gpus():
    d = llama.parse_devices(DEVICES)
    assert [x["id"] for x in d] == ["Vulkan0", "Vulkan1", "CUDA0"]
    assert [x["integrated"] for x in d] == [True, False, False]
    assert d[1]["free_mb"] == 3446 and d[2]["backend"] == "CUDA"


def test_release_build_for_each_machine():
    names = ["llama-b1-bin-win-vulkan-x64.zip", "llama-b1-bin-win-cpu-x64.zip", "llama-b1-bin-win-cuda-13.5-x64.zip",
             "cudart-llama-bin-win-cuda-13.5-x64.zip", "llama-b1-bin-ubuntu-vulkan-x64.tar.gz", "llama-b1-bin-macos-arm64.tar.gz"]
    assert llama.release_asset(names, "Windows", "AMD64", set()) == "llama-b1-bin-win-vulkan-x64.zip"
    assert llama.release_asset(names, "Windows", "AMD64", {"nvidia"}) == "llama-b1-bin-win-cuda-13.5-x64.zip"
    assert llama.release_asset(names, "Linux", "x86_64", set()) == "llama-b1-bin-ubuntu-vulkan-x64.tar.gz"
    assert llama.release_asset(names, "Darwin", "arm64", set()) == "llama-b1-bin-macos-arm64.tar.gz"


def test_gpu_lock_is_exclusive(tmp_path):
    p = tmp_path / "gpu.lock"
    with llama.GpuLock(p):
        try:
            with llama.GpuLock(p):
                raise AssertionError("second holder got the lock")
        except llama.GpuBusy:
            pass
    with llama.GpuLock(p):
        pass


def test_chat_formats():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert calib.render(msgs, "chatml", think=True) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nhello<|im_end|>\n"
    assert calib.render(msgs, "gemma").startswith("<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model")
    assert calib.template_kind("{% ... <|start_header_id|> ... %}") == "llama3" and calib.template_kind(None) == "chatml"


def test_secrets_are_removed():
    s = calib.redact("key sk-abcdefghijklmnopqrstuvwx and api_key = 'hunter2hunter2' and ghp_" + "a" * 30)
    assert "sk-abc" not in s and "hunter2" not in s and "ghp_aaa" not in s


def test_holdout_never_shares_a_session_with_calibration(tmp_path):
    proj = tmp_path / "projects" / "p"
    proj.mkdir(parents=True)
    for i in range(10):
        lines = []
        for j in range(5):
            lines.append({"type": "user", "message": {"content": f"session {i} question {j}: please explain this in detail"}})
            lines.append({"type": "assistant", "message": {"content": [{"type": "text", "text": f"SESSION-{i}-ANSWER " + "x" * 120}]}})
        (proj / f"s{i}.jsonl").write_text("\n".join(json.dumps(x) for x in lines), "utf8")
    info = calib.build(tmp_path / "out", claude=tmp_path / "projects", tokens=50_000, holdout_tokens=50_000)
    cal, hold = (tmp_path / "out" / "calib.txt").read_text("utf8"), (tmp_path / "out" / "holdout.txt").read_text("utf8")
    assert cal and hold and info["format"] == "chatml"
    for i in range(10):
        assert not (f"SESSION-{i}-" in cal and f"SESSION-{i}-" in hold)
