//! Normalized Levenshtein edit distance for discrete unit sequences.
//!
//! Unit cost: 0 for a match, 1 for insert / delete / substitute. The
//! normalized distance is `edit_distance / max(len(a), len(b))` (0 if both
//! sequences are empty).

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use rayon::prelude::*;

pub fn edit_distance(a: &[u32], b: &[u32]) -> usize {
    let len_a = a.len();
    let len_b = b.len();
    if len_a < len_b {
        return edit_distance(b, a);
    }
    if len_a == 0 {
        return len_b;
    } else if len_b == 0 {
        return len_a;
    }

    let len_b = len_b + 1;

    let mut pre;
    let mut tmp;
    let mut cur = vec![0; len_b];

    for i in 1..len_b {
        cur[i] = i;
    }

    for (i, &ca) in a.iter().enumerate() {
        pre = cur[0];
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            tmp = cur[j + 1];
            cur[j + 1] = std::cmp::min(
                tmp + 1,
                std::cmp::min(cur[j] + 1, pre + if ca == cb { 0 } else { 1 }),
            );
            pre = tmp;
        }
    }
    cur[len_b - 1]
}

pub fn normalized_edit_distance(a: &[u32], b: &[u32]) -> f64 {
    let edit_dist = edit_distance(a, b);
    let max_len = std::cmp::max(a.len(), b.len());
    if max_len == 0 {
        0.0
    } else {
        edit_dist as f64 / max_len as f64
    }
}

fn to_owned_u32(arr: &PyReadonlyArray1<u32>) -> Vec<u32> {
    arr.as_array().iter().copied().collect()
}

/// Owned discrete sequences, converted once for batched edit distance.
#[pyclass(name = "UnitsBank")]
pub struct UnitsBank {
    tokens: Vec<Vec<u32>>,
}

impl UnitsBank {
    fn from_u32_arrays(tokens: &[PyReadonlyArray1<'_, u32>]) -> Self {
        let owned = tokens.iter().map(to_owned_u32).collect();
        Self { tokens: owned }
    }

    fn cost_pairs(
        &self,
        py: Python<'_>,
        pairs_i: &[usize],
        pairs_j: &[usize],
        normalize: bool,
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
                    if normalize {
                        normalized_edit_distance(&self.tokens[i], &self.tokens[j])
                    } else {
                        edit_distance(&self.tokens[i], &self.tokens[j]) as f64
                    }
                })
                .collect()
        })
    }
}

#[pymethods]
impl UnitsBank {
    #[new]
    fn new(tokens: Vec<PyReadonlyArray1<'_, u32>>) -> Self {
        Self::from_u32_arrays(&tokens)
    }

    fn __len__(&self) -> usize {
        self.tokens.len()
    }

    /// Compute edit distances for many pairs in parallel.
    #[pyo3(signature = (pairs_i, pairs_j, normalize = true))]
    fn edit_cost_pairs(
        &self,
        py: Python<'_>,
        pairs_i: Vec<usize>,
        pairs_j: Vec<usize>,
        normalize: bool,
    ) -> Vec<f64> {
        self.cost_pairs(py, &pairs_i, &pairs_j, normalize)
    }
}

#[pyfunction]
fn py_edit_distance(a: Vec<u32>, b: Vec<u32>) -> usize {
    edit_distance(&a, &b)
}

#[pyfunction]
fn py_normalized_edit_distance(a: Vec<u32>, b: Vec<u32>) -> f64 {
    normalized_edit_distance(&a, &b)
}

#[pyfunction]
#[pyo3(signature = (tokens, pairs_i, pairs_j, normalize = true))]
fn py_edit_cost_pairs(
    py: Python<'_>,
    tokens: Vec<PyReadonlyArray1<'_, u32>>,
    pairs_i: Vec<usize>,
    pairs_j: Vec<usize>,
    normalize: bool,
) -> Vec<f64> {
    let bank = UnitsBank::from_u32_arrays(&tokens);
    bank.cost_pairs(py, &pairs_i, &pairs_j, normalize)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<UnitsBank>()?;
    m.add_function(wrap_pyfunction!(py_edit_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_normalized_edit_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_edit_cost_pairs, m)?)?;
    Ok(())
}
