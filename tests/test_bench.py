import sys

sys.path.insert(0, "engine")
from bench import merge  # noqa: E402


def test_flags_are_replaced_added_and_removed():
    p = {"name": "a", "args": ["-dev", "Vulkan1", "--jinja", "--cache-ram", "512"]}
    assert merge(p, {"args+": ["--cache-ram", "0", "--no-mmap"]})["args"] == ["-dev", "Vulkan1", "--jinja", "--cache-ram", "0", "--no-mmap"]
    assert merge(p, {"args+": ["-ctk", "q8_0", "-ctv", "q8_0"], "name": "b"})["args"][-4:] == ["-ctk", "q8_0", "-ctv", "q8_0"]
    assert merge(p, {"args+": ["--jinja", None]})["args"] == ["-dev", "Vulkan1", "--cache-ram", "512"]
    assert p["args"][-1] == "512"
