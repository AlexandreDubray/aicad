//! A switchable sink for structured events, written as JSON lines for offline analysis.
//!
//! # Purpose
//!
//! Timings and statistics of a long run (training epochs, MDD compilation, ...) are recorded
//! with `data_log!`, one JSON object per line, and read back afterwards (`pd.read_json(path,
//! lines=True)`). This is separate from the `log` crate, which carries text for a human reading a
//! terminal. While no sink is enabled a call site costs one relaxed atomic load: its arguments
//! are not evaluated and nothing is allocated, so call sites can stay in hot-ish code.
//!
//! The contract:
//!
//! - There is one process-wide sink. [`enable`] opens it (truncating the file) and fails if one
//!   is already open, so a log is never silently replaced; [`disable`] flushes and closes it.
//! - Every event is flushed as it is recorded. A crash loses at most the line being written, and
//!   a forgotten [`disable`] loses nothing (a `static` never runs its destructor).
//! - A diagnostics failure never aborts the run: if writing fails (disk full, file removed), one
//!   warning is logged and the sink is closed, so recording stops instead of failing repeatedly.
//! - A value that cannot be serialised (a non-finite float, say) is recorded as `null`.
//!
//! # Events
//!
//! Each line has an `"event"` field naming its kind, plus the fields given at the call site.
//! The scripts in `cpaior27` read these by name, so changing one is a change to that interface.
//!
//! - `build_info` (written by [`enable`], always the first line): the build that produced the
//!   log, see [`crate::build_info`]. `version`, `commit` (`null` if unknown), `rustc`, `target`,
//!   `profile`, `opt_level` and `features` (a list).
//! - `train_epoch` (`learning::train`): `epoch`, the phase timings `t_batch`, `t_forward`,
//!   `t_monitor`, `t_loss`, `t_backward`, `epoch_rt_s` and `epoch_loss`. When the loss ran belief
//!   propagation, also `bp_rounds_mean`, `bp_rounds_std`, `bp_rounds_min` and `bp_rounds_max`: the
//!   rounds it ran per sample over the epoch (fewer than `bp_rounds` once a tolerance stops them).
//! - `valid_epoch` (`learning::train`): `epoch`, `t_batch`, `t_forward`, `t_score`, `total_s`
//!   and `score`, and the same `bp_rounds_*` fields over the validation set.
//! - `mdd_compilation` (`learning::consformer::decomposed_mdd_loss`): `num_problems` (training and
//!   validation together) and `elapsed_s`.
//! - `loss_non_finite` (`learning::consformer::decomposed_mdd_loss`): written when the MDD loss of
//!   a batch is not finite, just before training stops on it (the epoch is the one after the last
//!   `train_epoch` line). `stage` says where the first non-finite value appeared
//!   (`probabilities`, `sample_loss`, `gradient` or `injection`), with `final_loss`, `cpu_loss`,
//!   `bp_rounds`, `batch_size`, the counts and first locations of the non-finite probabilities
//!   (`probs_non_finite`, `probs_first`) and gradient entries (`grad_non_finite`, `grad_first`),
//!   `samples_non_finite_loss`, `grad_max_abs`, and for the first bad sample (`constraints_sample`)
//!   the `constraints` whose computation went non-finite; with `injection`, `residual_max_abs`.
//!   Numbers that may be non-finite are written as strings.
//! - `bp_repair` (`local_search::repair`, the repair of the belief-propagation searches): one line
//!   per repaired row and iteration. `free` lists the variables the destroy freed; `prior` and
//!   `marginals` give, for each of them in that order, the probability of each value (indexed by
//!   raw value) before and after belief propagation, rounded to 4 decimals; `assignment` is the whole
//!   assignment before the repair, and `chosen` the values taken for the freed variables. The line
//!   says neither which problem nor which iteration it belongs to: rows of a batch are repaired in
//!   parallel, in no fixed order. To follow one problem, search it alone (a batch of one), so that
//!   the lines of the log are its iterations in order.
//!
//! Nothing is recorded unless the caller opens a sink: training, solving and compiling never
//! start one themselves. A script that wants the timings of a training run calls
//! `aicad.diagnostics.enable_data_log` before training and `disable_data_log` after it,
//! before running inference, so the file holds exactly what it asked for.
//!
//! # Design notes
//!
//! - **Fields are named after their identifier.** `data_log!("e", n = 3)` writes `"n": 3`, so a
//!   call site reads like the line it produces. A field named `event`, or given twice, would
//!   overwrite another one; the macro panics with the field's name instead (only when a sink is
//!   enabled, so the mistake shows up the first time a log is recorded).
//! - **One global sink.** Threading a handle through the training code would touch every
//!   signature for a facility that is off by default; the price is the single-sink rule above.

#![deny(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The open data log.
struct Sink {
    /// The log file, flushed after every event.
    writer: BufWriter<File>,
    /// Where the log is written, for error messages.
    path: PathBuf,
}

/// Whether a sink is open. Read without locking by every call site, so that a disabled log costs
/// one relaxed load.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// The process-wide sink, if one is open. `ENABLED` is true exactly while this holds a sink.
static SINK: Mutex<Option<Sink>> = Mutex::new(None);

/// The sink, usable even if a thread panicked while holding it: the worst case is one truncated
/// line, and a diagnostics facility must not turn that into a second panic.
fn lock_sink() -> MutexGuard<'static, Option<Sink>> {
    SINK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether a sink is open, that is, whether an event would be recorded.
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Starts recording to `path`, truncating it. Fails, without touching either file, if a sink is
/// already open (see the module documentation) or if `path` cannot be created.
pub fn enable(path: &Path) -> std::io::Result<()> {
    let mut sink = lock_sink();
    if let Some(open) = sink.as_ref() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "cannot record to {}: a data log is already being written to {}; disable it first",
                path.display(),
                open.path.display()
            ),
        ));
    }
    let file = File::create(path)?;
    *sink = Some(Sink {
        writer: BufWriter::new(file),
        path: path.to_path_buf(),
    });
    ENABLED.store(true, Ordering::Relaxed);
    drop(sink);
    log_build_info();
    Ok(())
}

/// Flushes and closes the sink; does nothing if none is open.
pub fn disable() {
    ENABLED.store(false, Ordering::Relaxed);
    if let Some(mut open) = lock_sink().take()
        && let Err(e) = open.writer.flush()
    {
        log::warn!("failed to flush the data log {}: {e}", open.path.display());
    }
}

// Only the learning code records events so far; the facility is not specific to it.
#[cfg_attr(
    not(feature = "learning"),
    allow(dead_code, unused_macros, unused_imports)
)]
/// Writes `value` as one line and flushes it. On a write error, logs one warning and closes the
/// sink (see the module documentation).
pub(crate) fn record(value: serde_json::Value) {
    let mut sink = lock_sink();
    let Some(open) = sink.as_mut() else {
        return;
    };
    // Serialising a `Value` cannot fail: its keys are strings and it holds no non-finite float
    // (`serde_json::to_value` already turned those into `null`).
    let line = value.to_string();
    let result = writeln!(open.writer, "{line}").and_then(|()| open.writer.flush());
    if let Err(e) = result {
        log::warn!(
            "writing the data log {} failed ({e}); recording stops",
            open.path.display()
        );
        ENABLED.store(false, Ordering::Relaxed);
        *sink = None;
    }
}

// Only the learning code records events so far; the facility is not specific to it.
#[cfg_attr(
    not(feature = "learning"),
    allow(dead_code, unused_macros, unused_imports)
)]
/// Records one event when a sink is enabled, and does nothing (one atomic load, arguments not
/// evaluated) otherwise. `event` names the kind; each `key = value` becomes a field of the same
/// JSON object. See the module documentation for the field rules.
///
/// ```ignore
/// data_log!("mdd_entropy", problem_idx = idx, row = row, var = v, entropy = h);
/// ```
macro_rules! data_log {
    ($event:expr, $($key:ident = $value:expr),+ $(,)?) => {
        if $crate::diagnostics::is_enabled() {
            let mut map = serde_json::Map::new();
            map.insert("event".to_string(), serde_json::Value::from($event));
            $(
                let previous = map.insert(
                    stringify!($key).to_string(),
                    serde_json::to_value(&$value).unwrap_or(serde_json::Value::Null),
                );
                assert!(
                    previous.is_none(),
                    "data_log!(\"{}\"): the field `{}` is given twice or clashes with the reserved field `event`",
                    $event,
                    stringify!($key),
                );
            )+
            $crate::diagnostics::record(serde_json::Value::Object(map));
        }
    };
}

#[cfg_attr(
    not(feature = "learning"),
    allow(dead_code, unused_macros, unused_imports)
)]
pub(crate) use data_log;

/// Says which build writes the log: one `log::info!` record and, as the first line of a data log,
/// the `build_info` event. See [`crate::build_info`].
fn log_build_info() {
    let info = crate::build_info::version();
    log::info!("aicad {info}");
    data_log!(
        "build_info",
        version = info.version,
        commit = info.commit,
        rustc = info.rustc,
        target = info.target,
        profile = info.profile,
        opt_level = info.opt_level,
        features = info.features,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    // The sink is process-wide, so the tests of this module must not overlap. Tests of other
    // modules do not take this lock and may record their own events while a sink is open, so the
    // events of these tests are named `test_...` and `Scenario::lines` keeps only those.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Holds the test lock, hands out a fresh path, and closes the sink even if the test panics.
    struct Scenario {
        _lock: MutexGuard<'static, ()>,
        path: PathBuf,
    }

    impl Scenario {
        fn new(name: &str) -> Self {
            let lock = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
            disable();
            let path = std::env::temp_dir()
                .join(format!("aicad_diag_{}_{name}.jsonl", std::process::id()));
            Scenario { _lock: lock, path }
        }

        fn lines(&self) -> Vec<serde_json::Value> {
            std::fs::read_to_string(&self.path)
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
                .filter(|event| {
                    event["event"]
                        .as_str()
                        .is_some_and(|e| e.starts_with("test_"))
                })
                .collect()
        }
    }

    impl Drop for Scenario {
        fn drop(&mut self) {
            disable();
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn events_are_written_one_per_line_with_their_fields() {
        let s = Scenario::new("round_trip");
        enable(&s.path).unwrap();
        data_log!("test_first", epoch = 3usize, loss = 0.5f64, split = "train");
        data_log!("test_second", values = vec![1, 2, 3]);
        disable();
        let lines = s.lines();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["event"], "test_first");
        assert_eq!(lines[0]["epoch"], 3);
        assert_eq!(lines[0]["loss"], 0.5);
        assert_eq!(lines[0]["split"], "train");
        assert_eq!(lines[1]["values"], serde_json::json!([1, 2, 3]));
    }

    #[test]
    fn a_log_starts_with_the_build_that_wrote_it() {
        let s = Scenario::new("build_info");
        enable(&s.path).unwrap();
        disable();
        let first: serde_json::Value = serde_json::from_str(
            std::fs::read_to_string(&s.path)
                .unwrap()
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(first["event"], "build_info");
        assert_eq!(first["version"], env!("CARGO_PKG_VERSION"));
        assert!(first["features"].is_array());
    }

    #[test]
    fn non_finite_floats_are_recorded_as_null() {
        let s = Scenario::new("non_finite");
        enable(&s.path).unwrap();
        data_log!("test_loss", value = f64::NAN);
        disable();
        assert!(s.lines()[0]["value"].is_null());
    }

    #[test]
    fn a_disabled_log_does_not_evaluate_its_arguments() {
        let _s = Scenario::new("disabled");
        let mut evaluated = false;
        data_log!(
            "test_never",
            flag = {
                evaluated = true;
                1
            }
        );
        assert!(!evaluated);
    }

    #[test]
    fn enabling_twice_fails_and_leaves_the_first_log_intact() {
        let s = Scenario::new("twice");
        let other = s.path.with_extension("other");
        enable(&s.path).unwrap();
        let err = enable(&other).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(err.to_string().contains("already being written"), "{err}");
        assert!(!other.exists(), "the refused log must not be created");
        data_log!("test_still_first", n = 1);
        disable();
        assert_eq!(s.lines().len(), 1);
        // Closing makes it possible to open another one.
        enable(&other).unwrap();
        disable();
        let _ = std::fs::remove_file(&other);
    }

    #[test]
    fn enabling_an_unwritable_path_fails_and_stays_disabled() {
        let s = Scenario::new("unwritable");
        let missing_dir = s.path.join("no").join("such").join("dir.jsonl");
        assert!(enable(&missing_dir).is_err());
        assert!(!is_enabled());
    }

    #[test]
    #[should_panic(expected = "clashes with the reserved field `event`")]
    fn a_field_named_event_is_refused() {
        let s = Scenario::new("reserved");
        enable(&s.path).unwrap();
        data_log!("kind", event = 1);
    }

    #[test]
    #[should_panic(expected = "is given twice")]
    fn a_repeated_field_is_refused() {
        let s = Scenario::new("repeated");
        enable(&s.path).unwrap();
        data_log!("kind", n = 1, n = 2);
    }

    // /dev/full accepts the open and fails every write with "no space left on device".
    #[cfg(target_os = "linux")]
    #[test]
    fn a_write_error_closes_the_sink_instead_of_failing_the_run() {
        let _s = Scenario::new("full");
        enable(Path::new("/dev/full")).unwrap();
        data_log!("test_lost", n = 1);
        assert!(!is_enabled(), "the first failed write must close the sink");
        // Later events are ignored without further errors.
        data_log!("test_also_lost", n = 2);
    }
}
