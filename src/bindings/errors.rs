//! The conversion of the crate's [`Error`] into Python exceptions.
//!
//! Each variant becomes the exception that a Python caller would catch for it, so that the
//! exceptions raised by the native module are those of the `aicad` package:
//!
//! | `Error` | Python exception |
//! |---|---|
//! | `InvalidArgument` | `ValueError` |
//! | `IncompatibleProblems` | `aicad.errors.ModelError` (a `ValueError`) |
//! | `Io` | `OSError` |
//! | `Checkpoint` | `aicad.errors.CheckpointError` |
//!
//! The message is the error's own (`Display`).

use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyType;

use crate::Error;

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        let message = error.to_string();
        match error {
            Error::InvalidArgument(_) => PyValueError::new_err(message),
            Error::IncompatibleProblems(_) => package_error("ModelError", message),
            Error::Io { .. } => PyOSError::new_err(message),
            Error::Checkpoint { .. } => package_error("CheckpointError", message),
        }
    }
}

/// The exception `name` of `aicad.errors` with `message`, or a `RuntimeError` if the module
/// cannot be imported (the native module used without its package).
fn package_error(name: &str, message: String) -> PyErr {
    Python::attach(|py| {
        let class = py
            .import("aicad.errors")
            .and_then(|module| module.getattr(name))
            .and_then(|class| class.cast_into::<PyType>().map_err(PyErr::from));
        match class {
            Ok(class) => PyErr::from_type(class, message),
            Err(_) => PyRuntimeError::new_err(message),
        }
    })
}
