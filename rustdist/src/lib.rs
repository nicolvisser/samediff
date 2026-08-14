mod dtw;
mod edit;

use pyo3::prelude::*;

#[pymodule]
fn rustdist(m: &Bound<'_, PyModule>) -> PyResult<()> {
    dtw::register(m)?;
    edit::register(m)?;
    Ok(())
}
