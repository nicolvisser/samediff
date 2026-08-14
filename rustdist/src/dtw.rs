//! DTW alignment costs for the same-different evaluation.
//!
//! The dynamic programming recursion and the frame-level distance functions
//! are direct ports of `speech_dtw/_dtw.pyx` from kamperh/speech_dtw, so that
//! results match Herman Kamper's reference implementation bit-for-bit (both
//! compute in f64). Duration normalization divides the alignment cost by
//! N + M, exactly as `multivariate_dtw_cost_*(s, t, dur_normalize=True)`.

use ndarray::{Array2, ArrayView2};
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    Cosine,
    Euclidean,
    EuclideanSquared,
}

impl Metric {
    fn parse(name: &str) -> Self {
        match name {
            "cosine" => Metric::Cosine,
            "euclidean" => Metric::Euclidean,
            "euclidean_squared" => Metric::EuclideanSquared,
            other => panic!(
                "Unknown metric {other:?}; expected cosine, euclidean or euclidean_squared"
            ),
        }
    }
}

#[inline]
fn cosine_dist(x: &[f64], y: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut norm_x = 0.0;
    let mut norm_y = 0.0;
    for i in 0..x.len() {
        dot += x[i] * y[i];
        norm_x += x[i] * x[i];
        norm_y += y[i] * y[i];
    }
    1.0 - dot / (norm_x.sqrt() * norm_y.sqrt())
}

#[inline]
fn euclidean_squared_dist(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..x.len() {
        let d = x[i] - y[i];
        sum += d * d;
    }
    sum
}

#[inline]
fn euclidean_dist(x: &[f64], y: &[f64]) -> f64 {
    euclidean_squared_dist(x, y).sqrt()
}

/// DTW alignment cost between vector time series `s` (N, D) and `t` (M, D).
///
/// Same recursion as Kamper's `_dtw.pyx`: cost matrix of shape (N+1, M+1)
/// initialized to DBL_MAX with cost[0, 0] = 0, filled with
/// `dist(i, j) + min(match, insertion, deletion)`. Implemented with two
/// rolling rows. If `dur_normalize`, the final cost is divided by N + M.
pub fn dtw_cost(s: ArrayView2<f64>, t: ArrayView2<f64>, metric: Metric, dur_normalize: bool) -> f64 {
    let n = s.nrows();
    let m = t.nrows();
    assert_eq!(s.ncols(), t.ncols(), "feature dimensions must match");
    assert!(n > 0 && m > 0, "empty sequences are not supported");

    let dist = match metric {
        Metric::Cosine => cosine_dist as fn(&[f64], &[f64]) -> f64,
        Metric::Euclidean => euclidean_dist,
        Metric::EuclideanSquared => euclidean_squared_dist,
    };

    // prev = cost_mat[i, :], cur = cost_mat[i + 1, :]
    let mut prev = vec![f64::MAX; m + 1];
    let mut cur = vec![f64::MAX; m + 1];
    prev[0] = 0.0;

    for i in 0..n {
        let s_row = s.row(i);
        let s_row = s_row.as_slice().expect("s must be C-contiguous");
        cur[0] = f64::MAX;
        for j in 0..m {
            let t_row = t.row(j);
            let t_row = t_row.as_slice().expect("t must be C-contiguous");
            let match_cost = prev[j];
            let insertion = prev[j + 1];
            let deletion = cur[j];
            let best = match_cost.min(insertion).min(deletion);
            cur[j + 1] = dist(s_row, t_row) + best;
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let cost = prev[m];
    if dur_normalize {
        cost / (n + m) as f64
    } else {
        cost
    }
}

fn to_owned_f64(arr: &PyReadonlyArray2<f32>) -> Array2<f64> {
    arr.as_array().mapv(|v| v as f64)
}

/// Owned f64 token features, converted once from float32 for batched DTW.
#[pyclass(name = "FeaturesBank")]
pub struct FeaturesBank {
    tokens: Vec<Array2<f64>>,
}

impl FeaturesBank {
    fn from_f32_arrays(tokens: &[PyReadonlyArray2<'_, f32>]) -> Self {
        let n_tokens = tokens.len();
        let dim = if n_tokens > 0 {
            tokens[0].as_array().ncols()
        } else {
            0
        };
        let owned = tokens
            .iter()
            .map(|t| {
                let arr = to_owned_f64(t);
                assert_eq!(
                    arr.ncols(),
                    dim,
                    "all tokens must have the same feature dimension"
                );
                assert!(arr.nrows() > 0, "tokens must have at least one frame");
                arr
            })
            .collect();
        Self { tokens: owned }
    }

    fn cost_pairs(
        &self,
        py: Python<'_>,
        pairs_i: &[usize],
        pairs_j: &[usize],
        metric: Metric,
        dur_normalize: bool,
    ) -> Vec<f64> {
        assert_eq!(
            pairs_i.len(),
            pairs_j.len(),
            "pairs_i and pairs_j must have the same length"
        );
        let n_tokens = self.tokens.len();
        for (&i, &j) in pairs_i.iter().zip(pairs_j) {
            assert!(i < n_tokens && j < n_tokens, "pair index out of range");
        }

        py.detach(|| {
            pairs_i
                .par_iter()
                .zip(pairs_j.par_iter())
                .map(|(&i, &j)| {
                    dtw_cost(
                        self.tokens[i].view(),
                        self.tokens[j].view(),
                        metric,
                        dur_normalize,
                    )
                })
                .collect()
        })
    }
}

#[pymethods]
impl FeaturesBank {
    #[new]
    fn new(tokens: Vec<PyReadonlyArray2<'_, f32>>) -> Self {
        Self::from_f32_arrays(&tokens)
    }

    fn __len__(&self) -> usize {
        self.tokens.len()
    }

    /// Compute DTW costs for many pairs in parallel (no further f32→f64 conversion).
    #[pyo3(signature = (pairs_i, pairs_j, metric = "cosine", dur_normalize = true))]
    fn dtw_cost_pairs(
        &self,
        py: Python<'_>,
        pairs_i: Vec<usize>,
        pairs_j: Vec<usize>,
        metric: &str,
        dur_normalize: bool,
    ) -> Vec<f64> {
        self.cost_pairs(py, &pairs_i, &pairs_j, Metric::parse(metric), dur_normalize)
    }
}

/// Compute the DTW cost for a single pair of (T, D) float32 arrays.
#[pyfunction]
#[pyo3(signature = (a, b, metric = "cosine", dur_normalize = true))]
fn py_dtw_cost(
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
    metric: &str,
    dur_normalize: bool,
) -> f64 {
    let a = to_owned_f64(&a);
    let b = to_owned_f64(&b);
    dtw_cost(a.view(), b.view(), Metric::parse(metric), dur_normalize)
}

/// Compute DTW costs for many pairs of tokens in parallel.
///
/// Convenience wrapper that converts tokens once for this call. Prefer
/// [`FeaturesBank`] when issuing multiple pair batches over the same tokens.
#[pyfunction]
#[pyo3(signature = (tokens, pairs_i, pairs_j, metric = "cosine", dur_normalize = true))]
fn py_dtw_cost_pairs(
    py: Python<'_>,
    tokens: Vec<PyReadonlyArray2<'_, f32>>,
    pairs_i: Vec<usize>,
    pairs_j: Vec<usize>,
    metric: &str,
    dur_normalize: bool,
) -> Vec<f64> {
    let bank = FeaturesBank::from_f32_arrays(&tokens);
    bank.cost_pairs(py, &pairs_i, &pairs_j, Metric::parse(metric), dur_normalize)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FeaturesBank>()?;
    m.add_function(wrap_pyfunction!(py_dtw_cost, m)?)?;
    m.add_function(wrap_pyfunction!(py_dtw_cost_pairs, m)?)?;
    Ok(())
}
