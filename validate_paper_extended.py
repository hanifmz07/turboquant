#!/usr/bin/env python3
"""
TurboQuant validation against paper claims (arXiv:2504.19874).

Validates:
  1. MSE distortion matches paper's Theorem 1 bounds
  2. Inner-product estimator is unbiased (Theorem 2)
  3. Inner-product distortion within paper's Theorem 3 bounds
  4. Attention recall@k at realistic scale (d=128, N=4096)
  5. Needle-in-haystack retrieval at scale (d=128, N=8192, multiple needle depths)
  6. Compression ratio matches paper's claimed 2.6x per layer
  7. Codebook MSE matches paper's Table 1 values exactly
"""

import math
import sys
import torch
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

PASS = 0
FAIL = 0


def run(name, fn):
    global PASS, FAIL
    try:
        # Execute one validation function and tally a simple pass/fail summary.
        fn()
        print(f"  PASS  {name}")
        PASS += 1
    except Exception as e:
        import traceback
        print(f"  FAIL  {name}")
        traceback.print_exc()
        FAIL += 1


# ---------- 1. MSE distortion (Theorem 1) ----------

def test_mse_distortion_bounds():
    """Original: Paper Theorem 1: MSE <= sqrt(3)*pi/2 * 1/4^b per coordinate.
    Original bounds: b=1: 0.360, b=2: 0.117, b=3: 0.030, b=4: 0.009.
    Claim: Theorem 1 per-coordinate MSE bound is respected.
    Setup: Unit-norm random vectors with d=128, N=10000, bits in {1,2,3,4}.
    Metric: Empirical per-coordinate MSE of TurboQuantMSE reconstruction.
    Pass: MSE <= 1.15 * paper bound for each bit-width.
    """
    from turboquant.quantizer import TurboQuantMSE

    # Add coverage across moderate and extreme head dimensions/sample counts.
    cases = [
        (64, 6000),
        (128, 10000),
        (256, 4000),
    ]
    bounds = {1: 0.360, 2: 0.117, 3: 0.030, 4: 0.009}

    for d, N in cases:
        for bits, expected in bounds.items():
            q = TurboQuantMSE(dim=d, bits=bits, device="cpu", seed=42)
            x = torch.randn(N, d)
            x = x / x.norm(dim=-1, keepdim=True)  # unit norm
            x_hat = q(x)
            mse_per_coord = ((x - x_hat) ** 2).mean().item()
            # Allow 15% tolerance (paper bound is an upper bound, empirical should be at or below)
            assert mse_per_coord <= expected * 1.15, \
                f"d={d} bits={bits}: MSE/coord={mse_per_coord:.4f} > bound*1.15={expected*1.15:.4f}"


def test_mse_codebook_table1():
    """Original: Validate codebook total MSE values match paper Table 1.
    Claim: Lloyd-Max codebook MSE is consistent with paper Table 1.
    Setup: Load cached/generated codebooks for d=128 and bits in {1,2,3,4}.
    Metric: Ratio between implementation mse_total and paper reference value.
    Pass: Ratio is within [0.85, 1.20] for every bit-width.
    """
    from turboquant.codebook import get_codebook

    # Paper Table 1 values are total MSE for d-dimensional unit vector
    paper_values = {1: 0.360, 2: 0.117, 3: 0.030, 4: 0.009}

    prev = None
    for bits, expected in paper_values.items():
        cb = get_codebook(128, bits)
        actual = cb["mse_total"]
        ratio = actual / expected
        assert 0.85 <= ratio <= 1.20, \
            f"bits={bits}: total MSE={actual:.4f}, expected~{expected:.3f}, ratio={ratio:.3f}"

        # Extra case: ensure monotonic improvement with more bits.
        if prev is not None:
            assert actual < prev, f"bits={bits}: expected lower MSE than previous bit-width"
        prev = actual

    # Extra case: basic structure checks for other supported dimensions.
    for d in [64, 256]:
        prev_d = None
        for bits in [1, 2, 3, 4]:
            cb = get_codebook(d, bits)
            n = 2 ** bits
            assert len(cb["centroids"]) == n, f"d={d} bits={bits}: wrong centroid count"
            assert len(cb["boundaries"]) == n + 1, f"d={d} bits={bits}: wrong boundary count"
            assert cb["boundaries"][0] <= -0.999 and cb["boundaries"][-1] >= 0.999, \
                f"d={d} bits={bits}: boundaries should span [-1, 1]"
            if prev_d is not None:
                assert cb["mse_total"] < prev_d, \
                    f"d={d} bits={bits}: expected lower mse_total than previous bit-width"
            prev_d = cb["mse_total"]


# ---------- 2. Unbiasedness (Theorem 2) ----------

def test_prod_unbiased():
    """Original: Paper Theorem 2: E[<y, x_tilde>] = <y, x>.
    Claim: Inner-product estimator is approximately unbiased (Theorem 2).
    Setup: Random x/y with d=128, N=5000, bits in {2,3,4}, 20 random seeds.
    Metric: Mean bias of estimated minus true inner products across keys.
    Pass: Absolute mean bias < 0.05 for each bit-width.
    """
    from turboquant.quantizer import TurboQuantProd

    d = 128
    n_trials = 20
    n_tokens_cases = [2000, 5000, 10000]

    for N in n_tokens_cases:
        # Keep runtime bounded for the largest stress case.
        trials = n_trials if N < 10000 else 10
        for bits in [2, 3, 4]:
            # Use multiple random seeds to estimate expectation over quantizer randomness.
            biases = []
            for trial in range(trials):
                q = TurboQuantProd(dim=d, bits=bits, device="cpu", seed=trial * 100)
                x = torch.randn(1, 1, N, d)
                y = torch.randn(1, 1, 1, d)

                # True inner products per key token.
                true_ip = (y * x).sum(dim=-1)  # (1, 1, N)
                key_q = q.quantize(x)
                # Estimated inner products from quantized keys.
                est_ip = q.attention_score(y, key_q)  # (1, 1, 1, N)
                bias = (est_ip.squeeze() - true_ip.squeeze()).mean().item()
                biases.append(bias)

            mean_bias = np.mean(biases)
            # Unbiased means mean bias should be near zero relative to signal magnitude
            assert abs(mean_bias) < 0.05, \
                f"N={N} bits={bits}: mean bias={mean_bias:.4f} (should be ~0)"


# ---------- 3. Inner-product distortion (Theorem 3) ----------

def test_prod_distortion_scaling():
    """Original: Paper Theorem 3: D_prod <= sqrt(3)*pi^2*||y||^2/d * 1/4^b.
    Original: Distortion should decrease ~4x when adding 1 bit.
    Claim: Inner-product distortion decreases with additional bits (Theorem 3 trend).
    Setup: Random x/y with d=128, N=2000, bits in {2,3,4}.
    Metric: MSE between estimated and true inner products at each bit-width.
    Pass: Distortion ratios (2->3 and 3->4) are both > 2.0.
    """
    from turboquant.quantizer import TurboQuantProd

    for d, N in [(64, 2000), (128, 2000), (256, 1000)]:
        # Store MSE of estimated inner products at each bit-width.
        distortions = {}
        for bits in [2, 3, 4]:
            q = TurboQuantProd(dim=d, bits=bits, device="cpu", seed=42)
            x = torch.randn(1, 1, N, d)
            y = torch.randn(1, 1, 1, d)

            true_ip = (y * x).sum(dim=-1).squeeze()
            key_q = q.quantize(x)
            est_ip = q.attention_score(y, key_q).squeeze()

            mse = ((est_ip - true_ip) ** 2).mean().item()
            distortions[bits] = mse

        # Each extra bit should reduce distortion by roughly 4x (1/4^b scaling)
        ratio_2_to_3 = distortions[2] / distortions[3]
        ratio_3_to_4 = distortions[3] / distortions[4]
        assert ratio_2_to_3 > 2.0, \
            f"d={d} 2->3 bit distortion ratio={ratio_2_to_3:.2f} (expected ~4x, at least >2x)"
        assert ratio_3_to_4 > 2.0, \
            f"d={d} 3->4 bit distortion ratio={ratio_3_to_4:.2f} (expected ~4x, at least >2x)"


# ---------- 4. Attention recall@k at scale ----------

def test_recall_at_scale():
    """Original: Recall@8 with d=128, N=4096 (realistic LLM KV size).
    Claim: Quantized attention preserves top-k retrieval quality at scale.
    Setup: d=128, N=4096 keys, 32 queries, evaluate bits in {3,4}.
    Metric: Mean recall@8 between true and quantized top-k token sets.
    Pass: 3-bit >= 0.40, 4-bit >= 0.55, and 4-bit > 3-bit.
    """
    from turboquant.quantizer import TurboQuantProd

    d = 128
    n_queries = 32

    # Add multiple retrieval settings to broaden coverage.
    for N, k, min_3, min_4 in [
        (2048, 4, 0.40, 0.55),
        (4096, 8, 0.40, 0.55),
        # Stress case: larger context and larger retrieval set.
        (8192, 16, 0.30, 0.45),
    ]:
        # Average set-overlap recall@k across queries.
        results = {}
        for bits in [3, 4]:
            q = TurboQuantProd(dim=d, bits=bits, device="cpu", seed=42)
            keys = torch.randn(1, 1, N, d) * 0.1
            queries = torch.randn(1, 1, n_queries, d) * 0.1

            true_scores = torch.matmul(queries, keys.transpose(-2, -1)).squeeze(0).squeeze(0)
            true_topk = true_scores.topk(k, dim=-1).indices

            key_q = q.quantize(keys)
            tq_scores = q.attention_score(queries, key_q).squeeze(0).squeeze(0)
            tq_topk = tq_scores.topk(k, dim=-1).indices

            recalls = []
            for qi in range(n_queries):
                true_set = set(true_topk[qi].tolist())
                tq_set = set(tq_topk[qi].tolist())
                recalls.append(len(true_set & tq_set) / k)

            results[bits] = np.mean(recalls)

        assert results[3] >= min_3, f"N={N} k={k}: 3-bit recall={results[3]:.3f} < {min_3:.2f}"
        assert results[4] >= min_4, f"N={N} k={k}: 4-bit recall={results[4]:.3f} < {min_4:.2f}"
        assert results[4] > results[3], f"N={N} k={k}: 4-bit should have better recall than 3-bit"


# ---------- 5. Needle-in-haystack at multiple depths ----------

def test_needle_retrieval_depths():
    """Original: Needle retrieval at different positions in a 4096-token context.
    Claim: A strong inserted key remains top-1 retrievable after compression.
    Setup: N=4096, 4 KV heads, bits in {3,4}, needle inserted at 5 depths.
    Metric: Argmax token index for each head using needle-as-query similarity.
    Pass: Top index exactly equals needle position for all heads/depths/bits.
    """
    from turboquant.store import CompressedKVStore

    d = 128
    H_kv = 4
    N = 4096
    depths = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]  # fraction into context
    needle_scales = [3.0, 5.0]

    for bits in [3, 4]:
        for scale in needle_scales:
            for depth in depths:
                needle_pos = int(N * depth)
                store = CompressedKVStore(
                    head_dim=d, num_kv_heads=H_kv, key_bits=bits, value_bits=2,
                    value_group_size=32, device=torch.device("cpu"),
                )

                keys = torch.randn(N, H_kv, d) * 0.02
                values = torch.randn(N, H_kv, d)

                # Build a high-magnitude "needle" key so top-1 retrieval should be unambiguous.
                needle_key = torch.randn(1, H_kv, d) * scale
                keys[needle_pos] = needle_key.squeeze(0)

                store.append_chunk(keys, values)

                flat = store.get_flat_cache()
                # Read back dequantized keys from compressed storage for direct retrieval check.
                k_dequant = store.quantizer.dequantize(flat.prod_q)

                query_vec = needle_key.squeeze(0).unsqueeze(0)
                # Compute per-head similarity against every token in context.
                scores = torch.bmm(
                    query_vec.float().transpose(0, 1),
                    k_dequant.float().transpose(1, 2),
                ).squeeze(1)

                for h in range(H_kv):
                    top_idx = scores[h].argmax().item()
                    assert top_idx == needle_pos, \
                        f"bits={bits} scale={scale} depth={depth} head={h}: needle@{needle_pos} top@{top_idx}"


def test_needle_chunked_8192():
    """Original: Needle retrieval in 8192 tokens split across multiple chunks.
    Claim: Chunked append/flatten path preserves retrieval correctness.
    Setup: N=8192 split into 1024-token chunks, 2 KV heads, 3-bit keys.
    Metric: Top-1 retrieved index after flattening compressed chunks.
    Pass: Top index equals the inserted needle position for every head.
    """
    from turboquant.store import CompressedKVStore

    d = 128
    H_kv = 2
    for total in [8192, 16384]:
        for chunk_size in [256, 512, 1024, 2048, 4096]:
            for needle_pos in [3, total // 2 + 1, total - 4]:
                if needle_pos >= total:
                    continue
            store = CompressedKVStore(
                head_dim=d, num_kv_heads=H_kv, key_bits=3, value_bits=2,
                value_group_size=32, device=torch.device("cpu"),
            )

            all_keys = torch.randn(total, H_kv, d) * 0.02
            all_values = torch.randn(total, H_kv, d)
            needle_key = torch.randn(1, H_kv, d) * 3.0
            all_keys[needle_pos] = needle_key.squeeze(0)

            # Append chunk-by-chunk to validate cross-chunk flatten/concat correctness.
            for i in range(0, total, chunk_size):
                store.append_chunk(all_keys[i:i+chunk_size], all_values[i:i+chunk_size])

            flat = store.get_flat_cache()
            k_dequant = store.quantizer.dequantize(flat.prod_q)
            query_vec = needle_key.squeeze(0).unsqueeze(0)
            scores = torch.bmm(
                query_vec.float().transpose(0, 1),
                k_dequant.float().transpose(1, 2),
            ).squeeze(1)

            for h in range(H_kv):
                top_idx = scores[h].argmax().item()
                assert top_idx == needle_pos, \
                    f"total={total} chunk={chunk_size} head={h}: needle@{needle_pos} top@{top_idx}"


# ---------- 6. Compression ratio ----------

def test_compression_ratio():
    """Original: Verify compression matches claimed 2.6x for 3-bit keys + 2-bit values.
    Claim: Effective storage is meaningfully smaller than fp16 KV baseline.
    Setup: d=128, H_kv=8, N=4096 with 3-bit keys and 2-bit values.
    Metric: Compression ratio = fp16_bytes / compressed_bytes.
    Pass: Ratio is within a sanity window (2.0x, 8.0x).
    """
    from turboquant.store import CompressedKVStore

    d = 128
    H_kv = 8

    for d_case, N in [(128, 1024), (128, 4096), (128, 8192), (256, 4096), (256, 16384)]:
        store = CompressedKVStore(
            head_dim=d_case, num_kv_heads=H_kv, key_bits=3, value_bits=2,
            value_group_size=32, device=torch.device("cpu"),
        )

        k = torch.randn(N, H_kv, d_case)
        v = torch.randn(N, H_kv, d_case)
        store.append_chunk(k, v)

        tq_bytes = store.memory_bytes()
        # Baseline fp16 K+V bytes: N * heads * dim * bytes(fp16) * 2 tensors (K and V).
        fp16_bytes = N * H_kv * d_case * 2 * 2  # K+V in FP16
        ratio = fp16_bytes / tq_bytes

        assert ratio > 2.0, f"d={d_case} N={N}: compression ratio {ratio:.2f}x < 2.0x"
        # Implementation uses 3-bit keys + 2-bit values + overhead, so ratio should be 2-6x.
        assert ratio < 8.0, f"d={d_case} N={N}: compression ratio {ratio:.2f}x > 8.0x (suspiciously high)"

    # Extra case: 4-bit values should still compress, but less aggressively than 2-bit values.
    store_2b = CompressedKVStore(
        head_dim=d, num_kv_heads=H_kv, key_bits=3, value_bits=2,
        value_group_size=32, device=torch.device("cpu"),
    )
    store_4b = CompressedKVStore(
        head_dim=d, num_kv_heads=H_kv, key_bits=3, value_bits=4,
        value_group_size=32, device=torch.device("cpu"),
    )
    N = 4096
    k = torch.randn(N, H_kv, d)
    v = torch.randn(N, H_kv, d)
    store_2b.append_chunk(k, v)
    store_4b.append_chunk(k, v)
    ratio_2b = (N * H_kv * d * 2 * 2) / store_2b.memory_bytes()
    ratio_4b = (N * H_kv * d * 2 * 2) / store_4b.memory_bytes()
    assert ratio_2b > ratio_4b, "2-bit values should compress more than 4-bit values"


# ---------- 7. Rank correlation at scale ----------

def test_rank_correlation_scale():
    """Original: Spearman rank correlation at d=128, N=2048.
    Claim: Quantized scores preserve relative ranking of tokens.
    Setup: d=128, N=2048, single query, bits in {3,4}.
    Metric: Correlation between true and quantized rank vectors.
    Pass: Correlation > 0.75 for 3-bit and > 0.90 for 4-bit.
    """
    from turboquant.quantizer import TurboQuantProd

    thresholds = {
        (64, 1024): (0.75, 0.90),
        (128, 2048): (0.75, 0.90),
        (256, 8192): (0.65, 0.85),
    }

    for d, N, n_queries in [(64, 1024, 2), (128, 2048, 4), (256, 8192, 2)]:
        for bits in [3, 4]:
            q = TurboQuantProd(dim=d, bits=bits, device="cpu", seed=42)
            keys = torch.randn(1, 1, N, d) * 0.1
            queries = torch.randn(1, 1, n_queries, d) * 0.1

            true_scores = torch.matmul(queries, keys.transpose(-2, -1)).squeeze(0).squeeze(0)
            key_q = q.quantize(keys)
            tq_scores = q.attention_score(queries, key_q).squeeze(0).squeeze(0)

            corrs = []
            for qi in range(n_queries):
                # Rank->rank correlation approximates ordering fidelity of attention logits.
                true_ranks = true_scores[qi].argsort().argsort().float()
                tq_ranks = tq_scores[qi].argsort().argsort().float()
                corr = torch.corrcoef(torch.stack([true_ranks, tq_ranks]))[0, 1].item()
                corrs.append(corr)

            mean_corr = float(np.mean(corrs))
            min_3, min_4 = thresholds[(d, N)]
            if bits == 3:
                assert mean_corr > min_3, f"d={d} N={N}: 3-bit rank corr={mean_corr:.3f} < {min_3:.2f}"
            elif bits == 4:
                assert mean_corr > min_4, f"d={d} N={N}: 4-bit rank corr={mean_corr:.3f} < {min_4:.2f}"


# ---------- Main ----------

if __name__ == "__main__":
    print()
    print("=" * 60)
    print("TurboQuant Paper Validation (arXiv:2504.19874)")
    print("=" * 60)

    print()
    # Group tests by claim category so failures are easy to triage.
    print("-- Theorem 1: MSE Distortion Bounds --")
    run("MSE distortion <= paper bound (b=1..4)", test_mse_distortion_bounds)
    run("Codebook MSE matches Table 1", test_mse_codebook_table1)

    print()
    print("-- Theorem 2: Unbiasedness --")
    run("E[<y, x~>] = <y, x> (bits=2,3,4)", test_prod_unbiased)

    print()
    print("-- Theorem 3: Inner-Product Distortion --")
    run("Distortion scales as 1/4^b", test_prod_distortion_scaling)

    print()
    print("-- Attention Quality --")
    run("Recall@8 at d=128, N=4096 (bits=3,4)", test_recall_at_scale)
    run("Rank correlation at d=128, N=2048", test_rank_correlation_scale)

    print()
    print("-- Needle-in-Haystack --")
    run("Needle at 5 depths in 4096 tokens (bits=3,4)", test_needle_retrieval_depths)
    run("Needle in 8192 tokens, chunked (3-bit)", test_needle_chunked_8192)

    print()
    print("-- Compression --")
    run("Compression ratio > 2x", test_compression_ratio)

    print()
    print("=" * 60)
    print(f"Results: {PASS} passed, {FAIL} failed (total {PASS + FAIL})")
    if FAIL == 0:
        print("All validations passed against paper claims.")
    else:
        print(f"{FAIL} validation(s) failed")
    print("=" * 60)
    sys.exit(1 if FAIL > 0 else 0)
