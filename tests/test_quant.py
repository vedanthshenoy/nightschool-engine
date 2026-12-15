import sys

sys.path.insert(0, "engine")
from quant import read_kl  # noqa: E402

OUT = """chunk   PPL   KL Divergence   Same top p
   1       1.8499 ±    0.0846       0.01336 ±    0.00106     4.164 ±  0.258 %    95.601 ±  0.641 %
   9       3.3363 ±    0.0819       0.06722 ±    0.00637     6.560 ±  0.328 %    93.983 ±  0.248 %

====== KL divergence statistics ======
Mean    KLD:   0.067222 ±   0.006366
99.0%   KLD:   0.999782
95.0%   KLD:   0.096491
Median  KLD:   0.004716
 1.0%   KLD:   0.000000
"""


def test_reads_the_final_numbers():
    assert read_kl(OUT) == {"kl_mean": 0.067222, "kl_median": 0.004716, "kl_95": 0.096491, "kl_99": 0.999782, "same_top": 93.983}
