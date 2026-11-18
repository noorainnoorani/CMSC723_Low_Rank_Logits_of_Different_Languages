"""Verification of the matrix pipeline (tasks 1-5 of the verification checklist).

Run from the repository root:  PYTHONPATH=src python -m pytest tests/test_verification.py -v
Everything runs on CPU: a tiny randomly initialised Llama stands in for the real model, so no
download or GPU is needed. Each test class matches one checklist item; see tests/VERIFICATION.md.
"""
import json
import random
import re
import unittest
from unittest import mock

import numpy as np
import torch

import lrm.data as data
from lrm.analysis import downsized, low_rank_errors, normalized_sv, singular_values, subsample_stats
from lrm.config import MATRIX_DIR
from lrm.matrix import extended_logit_matrix, future_topk
from lrm.model import LM

try:
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:  # pragma: no cover
    LlamaForCausalLM = None


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------

class ToyLM:
    """Hand-computable stand-in for LM. With t = sum(seq) + 1, the raw logits over a 4-token
    vocabulary are raw[z] = ((z + 1) * t) mod 5. For t not divisible by 5, this is a permutation of
    1..4, so the mean is 2.5 and the centered logits are raw - 2.5."""
    prefix = []
    device = "cpu"

    def centered_logits(self, seqs):
        out = []
        for s in seqs:
            t = sum(s) + 1
            raw = torch.tensor([((z + 1) * t) % 5 for z in range(4)], dtype=torch.float32)
            out.append(raw - raw.mean())
        return torch.stack(out)

    def centered_logits_shared_prefix(self, prefix, conts):
        return self.centered_logits([prefix + c for c in conts])


TRUE_VOCAB = 120     # the "tokenizer" size |Sigma|
PADDED_VOCAB = 128   # output-head rows (real models pad the head; the extra rows must be ignored)


def tiny_lm(seed=0, softcap=None):
    """The project's own LM class wrapped around a tiny random Llama (bypasses the HF download)."""
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=PADDED_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = LlamaForCausalLM(cfg).eval()
    # Random init gives nearly flat logits; scale the head so the top-k is well separated.
    with torch.no_grad():
        model.lm_head.weight.mul_(20)
    lm = LM.__new__(LM)
    lm.model, lm.base, lm.head = model, model.model, model.lm_head
    lm.softcap, lm.prefix, lm.pad_id = softcap, [1], 0
    lm.vocab_size, lm.device, lm.autocast_dtype, lm.recurrent = TRUE_VOCAB, "cpu", None, False
    return lm


@torch.no_grad()
def reference_centered(lm, seq):
    """Independent reference: plain full forward pass (no KV cache, no padding, no batching),
    log-softmax over the true vocabulary, minus its mean over all |Sigma| tokens."""
    logits = lm.model(input_ids=torch.tensor([seq])).logits[0, -1, :TRUE_VOCAB].double()
    if lm.softcap:
        logits = lm.softcap * torch.tanh(logits / lm.softcap)
    logp = torch.log_softmax(logits, -1)
    return logp - logp.mean()


def random_seqs(rng, n, lo, hi):
    return [[rng.randrange(2, TRUE_VOCAB) for _ in range(rng.randint(lo, hi))] for _ in range(n)]


# --------------------------------------------------------------------------------------------
# Task 1: matrix construction on a tiny 2 x 3 x 2 example
# --------------------------------------------------------------------------------------------

class Task1MatrixConstruction(unittest.TestCase):
    def test_hand_computed_2x3x2(self):
        """H = {[1], [5]}, F = {[0], [1], [2]}, k = 2, worked out by hand (see VERIFICATION.md).

        Top-2 from the future alone: f1 (t=1) -> z3, z2;  f2 (t=2) -> z1, z3;  f3 (t=3) -> z2, z0.
        Entry (h, (f, j)) = centered logit of topk[f][j] after h + f.
        """
        M, topk = extended_logit_matrix(ToyLM(), [[1], [5]], [[0], [1], [2]], k=2)
        self.assertEqual(topk.tolist(), [[3, 2], [1, 3], [2, 0]])
        expected = np.array([[0.5, -1.5, -1.5, -0.5, -0.5, 1.5],
                             [1.5, 0.5, 1.5, 0.5, 1.5, 0.5]], dtype=np.float32)
        self.assertEqual(M.shape, (2, 6))
        np.testing.assert_array_equal(M, expected)

    @unittest.skipIf(LlamaForCausalLM is None, "transformers not installed")
    def test_real_lm_2x3x2_against_bruteforce(self):
        """Same shape with the real LM code path (KV-cache sharing, padding, length sorting)."""
        lm = tiny_lm()
        rng = random.Random(1)
        H = random_seqs(rng, 2, 3, 9)
        F = [[5, 6, 7, 8, 9], [10], [11, 12, 13]]   # unequal lengths -> exercises sort + write-back
        k = 2
        M, topk = extended_logit_matrix(lm, H, F, k)
        self.assertEqual(M.shape, (2, 3 * 2))
        for h in range(2):
            for f in range(3):
                ref = reference_centered(lm, lm.prefix + H[h] + F[f])
                for j in range(k):
                    z = int(topk[f, j])
                    # Column index is future-major: f * k + j
                    self.assertAlmostEqual(float(M[h, f * k + j]), float(ref[z]), places=4,
                                           msg=f"h={h} f={f} j={j}")

    @unittest.skipIf(LlamaForCausalLM is None, "transformers not installed")
    def test_chunking_does_not_change_result(self):
        """Different chunk sizes (1 future per pass vs. many) must give the same matrix."""
        lm = tiny_lm()
        rng = random.Random(2)
        H, F = random_seqs(rng, 4, 2, 10), random_seqs(rng, 7, 1, 12)
        A, ta = extended_logit_matrix(lm, H, F, 5, max_chunk=64, chunk_tokens=10_000)
        B, tb = extended_logit_matrix(lm, H, F, 5, max_chunk=1)
        C, tc = extended_logit_matrix(lm, H, F, 5, max_chunk=64, chunk_tokens=20)
        self.assertTrue(torch.equal(ta, tb) and torch.equal(ta, tc))
        np.testing.assert_allclose(A, B, atol=1e-4)
        np.testing.assert_allclose(A, C, atol=1e-4)


# --------------------------------------------------------------------------------------------
# Task 2: mean-centering over the entire vocabulary
# --------------------------------------------------------------------------------------------

@unittest.skipIf(LlamaForCausalLM is None, "transformers not installed")
class Task2MeanCentering(unittest.TestCase):
    def setUp(self):
        self.lm = tiny_lm()
        self.seqs = random_seqs(random.Random(3), 5, 3, 15)

    def test_rows_cover_full_vocab_and_sum_to_zero(self):
        L = self.lm.centered_logits([self.lm.prefix + s for s in self.seqs])
        self.assertEqual(L.shape, (5, TRUE_VOCAB))          # all |Sigma| tokens, padded head rows dropped
        np.testing.assert_allclose(L.sum(-1).numpy(), 0, atol=1e-3)

    def test_equals_logprob_minus_full_vocab_mean(self):
        L = self.lm.centered_logits([self.lm.prefix + s for s in self.seqs])
        for i, s in enumerate(self.seqs):
            np.testing.assert_allclose(L[i].numpy(), reference_centered(self.lm, self.lm.prefix + s).numpy(),
                                       atol=1e-4)

    def test_not_centered_over_top_k_only(self):
        """If the mean had been taken over the top-50 tokens, the 50 selected entries would sum to 0."""
        k = 50
        L = self.lm.centered_logits([self.lm.prefix + s for s in self.seqs])
        top = L.topk(k, -1).values
        self.assertTrue((top.sum(-1) > 1.0).all(), top.sum(-1))
        # The matrix entries themselves: each (h, f) block of k columns is NOT mean zero.
        rng = random.Random(4)
        M, _ = extended_logit_matrix(self.lm, random_seqs(rng, 3, 2, 6), random_seqs(rng, 3, 2, 6), k)
        block_means = M.reshape(3, 3, k).mean(-1)
        self.assertTrue((block_means > 0.1).all(), block_means)

    def test_padded_head_rows_are_excluded(self):
        """Centering over all 128 head rows (incl. 8 padding rows) would give a different answer."""
        seq = self.lm.prefix + self.seqs[0]
        with torch.no_grad():
            raw = self.lm.model(input_ids=torch.tensor([seq])).logits[0, -1]
        wrong = (raw - raw.mean())[:TRUE_VOCAB]
        right = self.lm.centered_logits([seq])[0]
        self.assertGreater(float((wrong - right).abs().max()), 1e-3)

    def test_softcap_applied_before_centering(self):
        lm = tiny_lm(softcap=5.0)
        seq = lm.prefix + self.seqs[0]
        np.testing.assert_allclose(lm.centered_logits([seq])[0].numpy(), reference_centered(lm, seq).numpy(),
                                   atol=1e-4)


# --------------------------------------------------------------------------------------------
# Task 3: top-k chosen from each future alone
# --------------------------------------------------------------------------------------------

@unittest.skipIf(LlamaForCausalLM is None, "transformers not installed")
class Task3TopK(unittest.TestCase):
    def setUp(self):
        self.lm = tiny_lm()
        rng = random.Random(5)
        self.H, self.F = random_seqs(rng, 6, 3, 10), random_seqs(rng, 6, 1, 8)
        self.k = 10

    def test_topk_matches_future_alone(self):
        topk = future_topk(self.lm, self.F, self.k)
        self.assertEqual(tuple(topk.shape), (len(self.F), self.k))
        for f, fut in enumerate(self.F):
            ref = reference_centered(self.lm, self.lm.prefix + fut)
            self.assertEqual(topk[f].tolist(), ref.topk(self.k).indices.tolist())  # also descending order

    def test_topk_independent_of_histories(self):
        _, t1 = extended_logit_matrix(self.lm, self.H, self.F, self.k)
        _, t2 = extended_logit_matrix(self.lm, random_seqs(random.Random(99), 3, 5, 20), self.F, self.k)
        self.assertTrue(torch.equal(t1, t2))

    def test_history_dependent_topk_would_differ(self):
        """Sanity check that the test above is meaningful: the top-k after h + f differs from the
        top-k after f alone, so code that used h + f would fail test_topk_matches_future_alone."""
        topk = future_topk(self.lm, self.F, self.k)
        differ = sum(set(topk[f].tolist()) != set(reference_centered(self.lm, self.lm.prefix + self.H[h] + fut)
                                                 .topk(self.k).indices.tolist())
                     for f, fut in enumerate(self.F) for h in range(len(self.H)))
        self.assertGreater(differ, 0)

    def test_same_columns_for_every_history(self):
        """Every row uses the same column token set: entry (h, (f, j)) is always token topk[f, j]."""
        M, topk = extended_logit_matrix(self.lm, self.H, self.F, self.k)
        for h in range(len(self.H)):
            for f, fut in enumerate(self.F):
                ref = reference_centered(self.lm, self.lm.prefix + self.H[h] + fut)
                np.testing.assert_allclose(M[h, f * self.k:(f + 1) * self.k], ref[topk[f]].numpy(), atol=1e-4)


# --------------------------------------------------------------------------------------------
# Task 4: sampling of histories and futures
# --------------------------------------------------------------------------------------------

def fake_articles(n_docs, n_words=100):
    """Articles whose words name their document ('d012w034'), so every sample can be traced back."""
    return [" ".join(f"d{d:03d}w{w:03d}" for w in range(n_words)) for d in range(n_docs)]


def doc_of_text(sample, docs):
    hits = [i for i, t in enumerate(docs) if sample in t]
    assert len(hits) == 1, (sample, hits)
    return hits[0]


class Task4Sampling(unittest.TestCase):
    # ---- character protocol (paper: 50-200 chars) ----
    def test_char_window_split_length_rules_no_spaces(self):
        """Without spaces no snapping happens: |h| = l ~ U[l_min, l_max] exactly, |h| + |f| = l_max."""
        rng = random.Random(0)
        text = "".join(chr(0x3042 + (i % 80)) for i in range(5000))  # kana, no spaces (like ja/zh)
        lens = []
        for _ in range(3000):
            h, f = data.window_split(text, 50, 200, rng)
            self.assertTrue(50 <= len(h) <= 200)
            self.assertEqual(len(h) + len(f), 200)
            self.assertIn(h + f, text)                            # contiguous window
            lens.append(len(h))
        self.assertEqual((min(lens), max(lens)), (50, 200))
        self.assertAlmostEqual(np.mean(lens), 125, delta=3)       # uniform mean

    def test_char_window_split_length_rules_with_spaces(self):
        rng = random.Random(1)
        text = fake_articles(1, 600)[0]
        tol = round(0.075 * 200)                                  # split snapping tolerance (15)
        for _ in range(3000):
            h, f = data.window_split(text, 50, 200, rng)
            self.assertTrue(50 - tol - 1 <= len(h) <= 200, len(h))
            self.assertLessEqual(len(h) + len(f), 200)
            self.assertTrue((h + " " + f) in text or (h + f) in text)

    def test_char_histories_and_futures_from_disjoint_articles(self):
        docs = fake_articles(400)
        H, F = data.split_histories_futures(docs, 100, 100, 50, 200, seed=0)
        self.assertEqual((len(H), len(F)), (100, 100))
        dh = [doc_of_text(h, docs) for h in H]
        # A future can legitimately be only a few characters long (split near the window end); those
        # are too short to trace back to their article, so only futures containing a full word are traced.
        traceable = [f for f in F if re.search(r"d\d{3}w\d{3}", f)]
        self.assertGreater(len(traceable), 80)
        df = [doc_of_text(f, docs) for f in traceable]
        self.assertEqual(len(set(dh)), 100)                       # no article used twice
        self.assertEqual(len(set(df)), len(traceable))
        self.assertFalse(set(dh) & set(df))                       # no article in both H and F
        self.assertTrue(all(f for f in F))                        # zero-length futures dropped

    def test_char_sampling_is_seeded(self):
        docs = fake_articles(400)
        a = data.split_histories_futures(docs, 50, 50, 50, 200, seed=3)
        b = data.split_histories_futures(docs, 50, 50, 50, 200, seed=3)
        c = data.split_histories_futures(docs, 50, 50, 50, 200, seed=4)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    # ---- token protocol (12-48 tokens) ----
    def _token_samples(self, n=300, seed=0):
        docs = fake_articles(3 * n)
        encode = lambda s: s.split(" ")                           # one "token" per word
        with mock.patch.object(data, "iter_wikipedia", lambda lang, seed=0: iter(docs)):
            H, F = data.wikipedia_token_histories_futures("xx", encode, n, n, 12, 48, seed=seed)
        return docs, H, F

    def test_token_length_rules(self):
        _, H, F = self._token_samples()
        self.assertEqual((len(H), len(F)), (300, 300))
        lh, lf = [len(h) for h in H], [len(f) for f in F]
        self.assertTrue(all(12 <= x <= 48 for x in lh), (min(lh), max(lh)))
        self.assertTrue(all(1 <= x <= 36 for x in lf), (min(lf), max(lf)))   # 48 - l, l in [12, 47]
        self.assertAlmostEqual(np.mean(lh), 30, delta=2.5)

    def test_token_histories_and_futures_from_disjoint_articles(self):
        docs, H, F = self._token_samples()
        doc = lambda toks: {t[:4] for t in toks}
        for s in H + F:
            self.assertEqual(len(doc(s)), 1)                          # one window from one article
            d = int(next(iter(doc(s)))[1:4])
            self.assertIn(" ".join(s), docs[d])                       # contiguous
            self.assertNotEqual(s[0], f"d{d:03d}w000")                # first (partial) token skipped
        dh = [next(iter(doc(h))) for h in H]
        df = [next(iter(doc(f))) for f in F]
        self.assertEqual(len(set(dh)), len(H))
        self.assertEqual(len(set(df)), len(F))
        self.assertFalse(set(dh) & set(df))

    # ---- PolyMath (parallel) ----
    def test_polymath_disjoint_and_parallel_across_languages(self):
        ids = [f"{lv}-{i}" for lv in data.POLYMATH_LEVELS for i in range(125)]
        fake = {lang: {i: f"{lang} question {i} " + " ".join(f"w{j}" for j in range(30)) for i in ids}
                for lang in ("en", "sw")}
        with mock.patch.object(data, "load_polymath", lambda lang: fake[lang]):
            He, Fe = data.polymath_histories_futures("en", 250, 250)
            Hs, Fs = data.polymath_histories_futures("sw", 250, 250)
        pid = lambda s: re.search(r"question (\S+)", s)
        ih = [pid(h).group(1) for h in He]
        # Every history starts with its question id; ids of H and F partition the 500 problems.
        id_set = set(ids)
        self.assertEqual(len(set(ih)), 250)
        self.assertTrue(set(ih) <= id_set)
        self.assertEqual([pid(h).group(1) for h in Hs], ih)       # same problems in both languages
        self.assertEqual([len(f.split()) for f in Fe], [len(f.split()) for f in Fs])  # same cut position

    # ---- the saved metadata of the real experiment runs ----
    def test_saved_runs_obey_length_rules(self):
        runs = sorted(MATRIX_DIR.glob("*.json"))
        if not runs:
            self.skipTest("no saved run metadata")
        checked = 0
        for p in runs:
            m = json.loads(p.read_text())
            with self.subTest(run=m["tag"]):
                self.assertEqual(len(m["hist_tokens"]), m["n_hist"])
                self.assertEqual(len(m["fut_tokens"]), m["n_fut"])
                topk = np.array(m["topk"])
                self.assertEqual(topk.shape, (m["n_fut"], m["k"]))
                self.assertTrue(all(len(set(r)) == m["k"] for r in topk.tolist()))   # k distinct tokens
                self.assertTrue((topk >= 0).all() and (topk < m["vocab_size"]).all())
                if m["source"] != "wikipedia":
                    continue
                if m["units"] == "tokens":
                    self.assertTrue(all(m["l_min"] <= x <= m["l_max"] for x in m["hist_tokens"]))
                    self.assertTrue(all(1 <= x <= m["l_max"] - m["l_min"] for x in m["fut_tokens"]))
                else:
                    lo, hi = m["l_min"], m["l_max"]
                    tol = max(2, round(0.075 * hi))
                    self.assertTrue(all(lo - tol - 1 <= x <= hi for x in m["hist_chars_actual"]))
                    self.assertTrue(all(1 <= x <= hi - lo + tol for x in m["fut_chars_actual"]))
                checked += 1
        self.assertGreater(checked, 0)


# --------------------------------------------------------------------------------------------
# Task 5: SVD
# --------------------------------------------------------------------------------------------

class Task5SVD(unittest.TestCase):
    def test_hand_example_singular_values(self):
        """M M^T = [[7.5, -2.5], [-2.5, 7.5]] has eigenvalues 10 and 5, so sigma = (sqrt 10, sqrt 5)."""
        M, _ = extended_logit_matrix(ToyLM(), [[1], [5]], [[0], [1], [2]], k=2)
        np.testing.assert_allclose(M @ M.T, [[7.5, -2.5], [-2.5, 7.5]])
        np.testing.assert_allclose(singular_values(M), [np.sqrt(10), np.sqrt(5)], rtol=1e-12)
        np.testing.assert_allclose(normalized_sv(M), np.array([np.sqrt(10), np.sqrt(5)]) / np.sqrt(12))

    @unittest.skipIf(LlamaForCausalLM is None, "transformers not installed")
    def test_shape_is_n_by_nk_and_future_major(self):
        lm = tiny_lm()
        rng = random.Random(6)
        n, k = 8, 4
        H, F = random_seqs(rng, n, 2, 8), random_seqs(rng, n, 1, 8)
        M, topk = extended_logit_matrix(lm, H, F, k)
        self.assertEqual(M.shape, (n, n * k))
        T = np.zeros((n, n, k))
        for h in range(n):
            for f in range(n):
                T[h, f] = reference_centered(lm, lm.prefix + H[h] + F[f])[topk[f]].numpy()
        np.testing.assert_allclose(M, T.reshape(n, n * k), atol=1e-4)  # reshape(n, n*k) of [h, f, j]

    def test_singular_values_match_numpy(self):
        rng = np.random.default_rng(0)
        n, k = 30, 50
        M = (rng.standard_normal((n, n * k)) @ np.diag(rng.uniform(0.1, 3, n * k))).astype(np.float32)
        s = singular_values(M)
        self.assertEqual(len(s), n)                                       # min(n, nk) = n values
        np.testing.assert_allclose(s, np.linalg.svd(M.astype(np.float64), compute_uv=False), rtol=1e-12)
        np.testing.assert_allclose(s, np.linalg.svd(M, compute_uv=False), rtol=1e-4)   # float32 SVD
        np.testing.assert_allclose(s, np.sqrt(np.sort(np.linalg.eigvalsh(M.astype(np.float64) @ M.T.astype(np.float64)))[::-1]),
                                   rtol=1e-8)                              # sigma^2 = eig(M M^T)
        np.testing.assert_allclose(normalized_sv(M), s / np.sqrt(n * n * k))
        self.assertTrue(np.all(np.diff(s) <= 0))                          # descending

    def test_future_major_layout_is_respected_downstream(self):
        """Column order does not change singular values, but it does matter for downsizing,
        subsampling and the per-future KL. Check those keep each future's k columns together."""
        rng = np.random.default_rng(1)
        n, k = 16, 5
        T = rng.standard_normal((n, n, k))
        M = T.reshape(n, n * k)
        np.testing.assert_array_equal(downsized(M, n, k, 4), T[:8, :8].reshape(8, 8 * k))
        # Permuting the columns leaves the spectrum unchanged
        np.testing.assert_allclose(singular_values(M), singular_values(T.transpose(0, 2, 1).reshape(n, n * k)))
        # subsample_stats replicate 0 equals a direct computation on M[hi][:, fi]
        st = subsample_stats(M.astype(np.float32), n, n, k, reps=1, seed=0, return_sv=True)[0]
        g = np.random.default_rng(0)
        m = int(round(n / np.sqrt(2)))
        hi, fi = g.choice(n, m, replace=False), g.choice(n, m, replace=False)
        np.testing.assert_allclose(st["sv"], normalized_sv(T[hi][:, fi].reshape(m, -1)), rtol=1e-6)
        # Rank-n approximation is exact; rank-1 is not.
        err = low_rank_errors(M, k, (1, n))
        self.assertLess(err[-1]["rel_fro"], 1e-10)
        self.assertLess(abs(err[-1]["kl"]), 1e-10)
        self.assertGreater(err[0]["rel_fro"], 0.1)


if __name__ == "__main__":
    unittest.main()
