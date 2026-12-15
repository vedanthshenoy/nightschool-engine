from nsengine import quant, stats

OUT = """chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       1.8481 ±    0.0841       0.00350 ±    0.00627       0.02000 ±    0.00180     5.043 ±  0.288 %    95.000 ±  0.668 %
   2       2.3889 ±    0.0940       0.01302 ±    0.00523       0.03000 ±    0.00224     5.194 ±  0.323 %    94.000 ±  0.499 %
   3       2.2420 ±    0.0724       0.01413 ±    0.00483       0.04000 ±    0.00316     5.419 ±  0.321 %    93.000 ±  0.390 %

====== KL divergence statistics ======
Mean    KLD:   0.040000 ±   0.006366
99.0%   KLD:   0.999782
95.0%   KLD:   0.096491
Median  KLD:   0.004716

====== Token probability statistics ======
Same top p: 93.000 ± 0.330 %
"""


def test_summary_and_chunks_from_running_means():
    r = stats.read_kl(OUT)
    assert (r["kl_mean"], r["kl_99"], r["kl_95"], r["kl_median"], r["same_top"]) == (0.04, 0.999782, 0.096491, 0.004716, 93.0)
    assert r["chunks"] == [0.02, 0.04, 0.06]  # running means 0.02, 0.03, 0.04 over equal chunks


def test_paired_sees_a_small_steady_gain_and_ignores_noise():
    hard_easy = [0.05, 0.5, 0.1, 0.6, 0.07, 0.3, 0.2, 0.4]
    steady = [x * 0.9 for x in hard_easy]
    assert stats.verdict(stats.paired(hard_easy, steady)) == "better"
    assert stats.verdict(stats.paired(steady, hard_easy)) == "worse"
    noisy = [x * (1.1 if i % 2 else 0.9) for i, x in enumerate(hard_easy)]
    assert stats.verdict(stats.paired(hard_easy, noisy)) == "same"
    assert stats.verdict(stats.paired([0.1], [0.05])) == "unknown"


def test_plan_spends_bits_where_they_buy_most():
    s = {"base": "Q4_K_S", "base_gb": 1.0, "base_kl": 0.10, "groups": {"a": {"pattern": "A"}, "b": {"pattern": "B"}, "c": {"pattern": "C"}},
         "rows": [{"group": "a", "to": "q3_K", "mb": -100, "d_kl": 0.050}, {"group": "a", "to": "q6_K", "mb": 100, "d_kl": -0.030},
                  {"group": "b", "to": "q3_K", "mb": -100, "d_kl": 0.005}, {"group": "b", "to": "q6_K", "mb": 100, "d_kl": -0.002},
                  {"group": "c", "to": "q3_K", "mb": -50, "d_kl": 0.020}, {"group": "c", "to": "q6_K", "mb": 50, "d_kl": -0.001}]}
    same = quant.plan(s, 1.0)
    assert same["changes"] == {"a": "q6_K", "b": "q3_K"}  # take bits from the group that does not care, give them to the one that does
    assert same["predicted_gb"] <= 1.0 and abs(same["predicted_kl"] - 0.075) < 1e-9
    small = quant.plan(s, 0.9)
    assert small["predicted_gb"] <= 0.9 and small["changes"].get("b") == "q3_K"
    assert quant.plan(s, 0.7) == {"fits": False, "smallest_gb": 0.75}
    assert quant.plan(s, 2.0)["changes"] == {"a": "q6_K", "b": "q6_K", "c": "q6_K"}


def test_group_names_with_slashes_make_plain_file_names(tmp_path, monkeypatch):
    monkeypatch.setattr(quant, "model_dir", lambda src: tmp_path / "m")
    lab = quant.Lab(tmp_path / "x-BF16.gguf")
    p = lab.model_path("sense Q4_K_S attn_q/k/v/output q3_K")
    assert p.parent == tmp_path / "m" and "/" not in p.name and " " not in p.name
