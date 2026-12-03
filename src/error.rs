//! [`Error`], the errors that the functions of the crate return.
//!
//! # Meaning
//!
//! A function that can fail on what it is given returns [`Result<T>`](Result), whose error tells
//! what kind of failure it was and, in its message, which argument, problem or file is at fault
//! and why. Each kind is a variant of [`Error`], so that a caller can react to one kind (a missing
//! checkpoint, say) and pass the others on; the message is for the person reading it.
//!
//! The mistakes of a caller that a correct program never makes (an index out of range, a diagram
//! asked for its root while it is unsatisfiable) still panic, with a message, as documented under
//! *Panics* where they can happen.
//!
//! # Design notes
//!
//! - **One enum for the crate.** The failures are few and of few kinds, and most functions that
//!   fail can fail in several of them (a search that loads a checkpoint and then checks its
//!   problems), so one type serves every function, as `std::io::Error` does for I/O.
//! - **Non-exhaustive.** A new kind of failure is not a breaking change; a `match` on an
//!   [`Error`] needs a wildcard arm.
//! - **Plain data.** The variants hold a message, and the I/O error that caused the failure when
//!   there is one ([`std::error::Error::source`]), so an [`Error`] is `Send + Sync + 'static` and
//!   can cross threads and be boxed into any error type.
//! - **Python.** The bindings turn each variant into an exception of `aicad.errors` (see the
//!   Python package): an invalid argument into `ValueError`, incompatible problems into
//!   `ModelError`, an I/O failure into `OSError` and a checkpoint failure into `CheckpointError`.

use std::fmt;
use std::path::PathBuf;

/// The errors that the functions of the crate return. See the [module documentation](self).
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// An argument is not one the function accepts. The message names the argument and says
    /// what is wrong with it.
    InvalidArgument(String),
    /// The problems given cannot be handled together, or not by this search or this network (for
    /// instance problems with different numbers of variables given to a network that reads them
    /// in one batch). The message says what they disagree on.
    IncompatibleProblems(String),
    /// A file or a directory could not be read or written.
    Io {
        /// What was being done, for instance "create the checkpoint directory".
        action: String,
        /// The file or the directory.
        path: PathBuf,
        /// The failure reported by the operating system.
        source: std::io::Error,
    },
    /// A checkpoint (a saved network and its configuration) is missing, unreadable, or does not
    /// fit the problems or the search it is used for.
    Checkpoint {
        /// The checkpoint directory, or the file in it.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
}

/// The result of the functions of the crate that can fail.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// An [`Error::InvalidArgument`] with `message`.
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    /// An [`Error::IncompatibleProblems`] with `message`.
    pub fn incompatible_problems(message: impl Into<String>) -> Self {
        Self::IncompatibleProblems(message.into())
    }

    /// An [`Error::Io`]: `action` on `path` failed with `source`.
    pub fn io(action: impl Into<String>, path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            action: action.into(),
            path: path.into(),
            source,
        }
    }

    /// An [`Error::Checkpoint`] about `path`.
    pub fn checkpoint(path: impl Into<PathBuf>, message: impl Into<String>) -> Self {
        Self::Checkpoint {
            path: path.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Self::IncompatibleProblems(message) => write!(f, "incompatible problems: {message}"),
            Self::Io {
                action,
                path,
                source,
            } => write!(f, "cannot {action} {}: {source}", path.display()),
            Self::Checkpoint { path, message } => {
                write!(f, "checkpoint {}: {message}", path.display())
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_message_says_the_kind_and_what_is_wrong() {
        assert_eq!(
            Error::invalid_argument("bp_tolerance must be non-negative, got -1").to_string(),
            "invalid argument: bp_tolerance must be non-negative, got -1"
        );
        assert_eq!(
            Error::checkpoint("runs/a", "no config.json").to_string(),
            "checkpoint runs/a: no config.json"
        );
        let io = Error::io(
            "create the checkpoint directory",
            "runs/b",
            std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"),
        );
        assert_eq!(
            io.to_string(),
            "cannot create the checkpoint directory runs/b: denied"
        );
        assert!(std::error::Error::source(&io).is_some());
    }

    #[test]
    fn an_error_crosses_threads_and_boxes() {
        fn takes<E: std::error::Error + Send + Sync + 'static>(_: E) {}
        takes(Error::incompatible_problems(
            "different numbers of variables",
        ));
        let boxed: Box<dyn std::error::Error + Send + Sync> = Error::invalid_argument("x").into();
        assert_eq!(boxed.to_string(), "invalid argument: x");
    }
}
