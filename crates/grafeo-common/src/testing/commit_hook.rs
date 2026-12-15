//! Runs a test's code inside a commit or a checkpoint, to check what other
//! threads can do meanwhile: right after a commit's epoch is assigned
//! (`after_next_commit_epoch`), once its WAL group is written and the
//! commit lock released but before it is synced and published
//! (`after_next_commit_written`), once its versions are stamped but before
//! its events are reported (`after_next_commit_stamped`), once its events
//! are reported but before the commit is complete
//! (`after_next_commit_logged`), inside a checkpoint once it reclaimed
//! deleted rows and before it holds commits off
//! (`before_next_checkpoint_hold`), inside a checkpoint while it holds
//! commits off, before it writes its image (`during_next_checkpoint`),
//! inside a checkpoint once it let commits go on again and wrote its first
//! row group's chunks, while it writes the rest
//! (`during_next_checkpoint_write`), or
//! inside a change outside any commit (a schema statement, a graph command, an
//! RDF update, a direct write, a direct graph or index call, an import or an
//! RDF batch insert) once it holds commits off and before it changes anything
//! (`during_next_held_change`), or after a backend write has been applied
//! and recorded (`after_next_data_write`), at a step of the next RDF
//! commit's apply under the dataset guard (`during_next_rdf_apply`), or
//! while the next RDF load builds the write set that the transactions open
//! across it check their commits against (`during_next_load_writes`), or
//! once a GraphQL query over RDF has resolved its names and before it runs
//! (`after_next_graphql_names`), or once a direct call has built a vector or
//! text index and before the index is installed (`after_next_index_build`).
//! `fail_next_change_record`
//! makes the recording of a direct write's change fail.
//! `checkpoints_started` counts the checkpoints started on a database
//! file, from any thread (the engine calls [`count_checkpoint`]).
//!
//! With the `testing-statement-injection` feature, the `run_*` functions run
//! the hook armed on the calling thread, once. Hooks are thread-local, so only
//! a commit or checkpoint on the thread that armed one runs it. Without the
//! feature only the `run_*` functions and [`count_checkpoint`] exist, as
//! no-ops for the code that calls them (nothing is counted): a test that arms
//! a hook or reads the count needs the feature, or it does not compile, so it
//! cannot pass without its hook.

#[cfg(feature = "testing-statement-injection")]
mod inner {
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    type Hook = Box<dyn FnOnce()>;
    type WriteHook =
        Box<dyn FnOnce() -> Result<(), crate::testing::statement_failure::InjectedFailure>>;

    thread_local! {
        static AFTER_EPOCH: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_DATA_WRITE: RefCell<Option<WriteHook>> = const { RefCell::new(None) };
        static FAIL_RECORD: RefCell<bool> = const { RefCell::new(false) };
        static AFTER_WRITTEN: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_STAMPED: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_LOGGED: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_BACKUP_STATE_READ: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_BACKUP_SEGMENT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_BACKUP_WAIT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_CHECKPOINT_HOLD: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static DURING_CHECKPOINT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static DURING_CHECKPOINT_WRITE: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static DURING_RESTORE_WINDOW: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static DURING_RESTORE_REFILL: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static DURING_HELD_CHANGE: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static DURING_CHECKPOINT_ARM: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_FIRST_COMMIT_ARMING: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_FIRST_COMMIT_ARMING: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static DURING_RDF_APPLY: RefCell<Option<(super::RdfApplyStep, Hook)>> =
            const { RefCell::new(None) };
        static DURING_LOAD_WRITES: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_GRAPHQL_NAMES: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_INDEX_BUILD: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    /// Arms `hook` to run once, in the next direct call on this thread that
    /// creates or rebuilds a vector or text index, once the index is built
    /// and before it is installed.
    pub fn after_next_index_build(hook: impl FnOnce() + 'static) {
        AFTER_INDEX_BUILD.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`after_next_index_build`] hook armed on this thread, if any.
    /// Called by a direct index creation between its build and its install.
    #[inline]
    pub fn run_after_index_build() {
        if let Some(hook) = AFTER_INDEX_BUILD.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, in the next GraphQL query over RDF on this
    /// thread, once it has resolved its names and before it runs.
    pub fn after_next_graphql_names(hook: impl FnOnce() + 'static) {
        AFTER_GRAPHQL_NAMES.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`after_next_graphql_names`] hook armed on this thread, if
    /// any. Called by a GraphQL query over RDF between its names and its run.
    #[inline]
    pub fn run_after_graphql_names() {
        if let Some(hook) = AFTER_GRAPHQL_NAMES.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next RDF load on this thread,
    /// while it builds the write set that the transactions open across it
    /// check their commits against.
    pub fn during_next_load_writes(hook: impl FnOnce() + 'static) {
        DURING_LOAD_WRITES.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`during_next_load_writes`] hook armed on this thread, if
    /// any. Called by an RDF load where it builds its write set.
    #[inline]
    pub fn run_during_load_writes() {
        if let Some(hook) = DURING_LOAD_WRITES.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next RDF commit apply on this
    /// thread, at `step`: while it holds the dataset's apply guard.
    pub fn during_next_rdf_apply(step: super::RdfApplyStep, hook: impl FnOnce() + 'static) {
        DURING_RDF_APPLY.with(|slot| *slot.borrow_mut() = Some((step, Box::new(hook))));
    }

    /// Runs the [`during_next_rdf_apply`] hook armed on this thread for
    /// `step`, if any. Called by the RDF store's commit apply at each step.
    #[inline]
    pub fn run_during_rdf_apply(step: super::RdfApplyStep) {
        let hook = DURING_RDF_APPLY.with(|slot| {
            let mut slot = slot.borrow_mut();
            match slot.take() {
                Some((armed, hook)) if armed == step => Some(hook),
                other => {
                    *slot = other;
                    None
                }
            }
        });
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Arms `hook` to run once inside the next arming of the automatic
    /// checkpointer on this thread, once the WAL's mark is armed and before
    /// the arming looks whether work already waits.
    pub fn during_next_checkpoint_arm(hook: impl FnOnce() + 'static) {
        DURING_CHECKPOINT_ARM.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`during_next_checkpoint_arm`] hook armed on this thread, if
    /// any. Called by the engine's checkpointer as it arms.
    #[inline]
    pub fn run_during_checkpoint_arm() {
        if let Some(hook) = DURING_CHECKPOINT_ARM.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once on this thread just before the next restart
    /// of the checkpointer of a database without a WAL arms its first-commit
    /// hook.
    pub fn before_next_first_commit_arming(hook: impl FnOnce() + 'static) {
        BEFORE_FIRST_COMMIT_ARMING.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`before_next_first_commit_arming`] hook armed on this
    /// thread, if any.
    #[inline]
    pub fn run_before_first_commit_arming() {
        if let Some(hook) = BEFORE_FIRST_COMMIT_ARMING.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once on this thread just after the next restart of
    /// the checkpointer of a database without a WAL armed its first-commit
    /// hook, before it starts the thread for a change that came first.
    pub fn after_next_first_commit_arming(hook: impl FnOnce() + 'static) {
        AFTER_FIRST_COMMIT_ARMING.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`after_next_first_commit_arming`] hook armed on this thread,
    /// if any.
    #[inline]
    pub fn run_after_first_commit_arming() {
        if let Some(hook) = AFTER_FIRST_COMMIT_ARMING.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms a one-shot hook after the next changed backend write is recorded
    /// on this thread. Returning an error or panicking exercises the caller's
    /// cleanup after a completed write, before the rest of its operation.
    pub fn after_next_data_write(
        hook: impl FnOnce() -> Result<(), crate::testing::statement_failure::InjectedFailure> + 'static,
    ) {
        AFTER_DATA_WRITE.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the data-write hook armed on this thread, if any.
    ///
    /// # Errors
    ///
    /// Returns the armed hook's injected failure.
    #[inline]
    pub fn run_after_data_write() -> Result<(), crate::testing::statement_failure::InjectedFailure>
    {
        match AFTER_DATA_WRITE.with(|slot| slot.borrow_mut().take()) {
            Some(hook) => hook(),
            None => Ok(()),
        }
    }

    /// Makes the next change a direct write records on this thread fail to
    /// be recorded, after the write is applied: the failure that poisons the
    /// database, since the log would miss the write.
    pub fn fail_next_change_record() {
        FAIL_RECORD.with(|slot| *slot.borrow_mut() = true);
    }

    /// Whether a recording of a change on this thread was armed to fail
    /// ([`fail_next_change_record`]), once.
    #[inline]
    #[must_use]
    pub fn run_change_record() -> bool {
        FAIL_RECORD.with(|slot| std::mem::take(&mut *slot.borrow_mut()))
    }

    /// The checkpoints started on each database file.
    static CHECKPOINTS: Mutex<Vec<(PathBuf, usize)>> = Mutex::new(Vec::new());

    /// Arms `hook` to run once, inside the next commit on this thread, right
    /// after its commit epoch is assigned.
    pub fn after_next_commit_epoch(hook: impl FnOnce() + 'static) {
        AFTER_EPOCH.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Arms `hook` to run once, inside the next commit on this thread, once
    /// its WAL group is written and the commit lock released, before the
    /// commit is synced and published.
    pub fn after_next_commit_written(hook: impl FnOnce() + 'static) {
        AFTER_WRITTEN.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`after_next_commit_written`] hook armed on this thread, if
    /// any. Called by the engine's commit.
    #[inline]
    pub fn run_after_commit_written() {
        if let Some(hook) = AFTER_WRITTEN.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next commit on this thread, once
    /// its versions are stamped and before the commit is complete.
    pub fn after_next_commit_stamped(hook: impl FnOnce() + 'static) {
        AFTER_STAMPED.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Arms `hook` to run once, inside the next commit on this thread, once
    /// its events and WAL records are written and before the commit is
    /// complete.
    pub fn after_next_commit_logged(hook: impl FnOnce() + 'static) {
        AFTER_LOGGED.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Arms `hook` to run once after the next backup on this thread reads
    /// the state and selects the file it will write, before that write.
    pub fn after_next_backup_state_read(hook: impl FnOnce() + 'static) {
        AFTER_BACKUP_STATE_READ.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the backup state-read hook armed on this thread, if any.
    #[inline]
    pub fn run_after_backup_state_read() {
        if let Some(hook) = AFTER_BACKUP_STATE_READ.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once after the next incremental backup on this
    /// thread copied a WAL segment, before it opens the next one.
    pub fn after_next_backup_segment_copied(hook: impl FnOnce() + 'static) {
        AFTER_BACKUP_SEGMENT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the backup segment hook armed on this thread, if any.
    #[inline]
    pub fn run_after_backup_segment_copied() {
        if let Some(hook) = AFTER_BACKUP_SEGMENT.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once before the next backup on this thread waits
    /// for another backup on the same database to finish.
    pub fn before_next_backup_wait(hook: impl FnOnce() + 'static) {
        BEFORE_BACKUP_WAIT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the backup wait hook after contention, before waiting.
    #[inline]
    pub fn run_before_backup_wait() {
        if let Some(hook) = BEFORE_BACKUP_WAIT.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next checkpoint on this thread,
    /// once it reclaimed the deleted rows that wait and before it holds
    /// commits off: a commit in it lands between the checkpoint's two
    /// reclamations.
    pub fn before_next_checkpoint_hold(hook: impl FnOnce() + 'static) {
        BEFORE_CHECKPOINT_HOLD.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`before_next_checkpoint_hold`] hook armed on this thread,
    /// if any. Called by the engine's checkpoint before it holds commits.
    #[inline]
    pub fn run_before_checkpoint_hold() {
        if let Some(hook) = BEFORE_CHECKPOINT_HOLD.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next checkpoint on this thread,
    /// while it holds commits off and before it writes its image.
    pub fn during_next_checkpoint(hook: impl FnOnce() + 'static) {
        DURING_CHECKPOINT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Arms `hook` to run once, inside the next checkpoint, copy or export on
    /// this thread, as soon as it let commits go on again (its snapshot is
    /// taken), before it writes the sections it reads at the snapshot (the
    /// LPG and RDF sections). An image written without letting commits go
    /// first runs it in the LPG section's writer, after its first row group.
    pub fn during_next_checkpoint_write(hook: impl FnOnce() + 'static) {
        DURING_CHECKPOINT_WRITE.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`during_next_checkpoint_write`] hook armed on this thread,
    /// if any. Called where a checkpoint, copy or export lets commits go on,
    /// and by the LPG section's writer after it handed a row group's chunks
    /// to the file, holding no lock of the store.
    #[inline]
    pub fn run_during_checkpoint_write() {
        if let Some(hook) = DURING_CHECKPOINT_WRITE.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next snapshot restore on this
    /// thread, after its first count of the open work and before it holds
    /// commits: the window a copy can still start in.
    pub fn during_next_restore_window(hook: impl FnOnce() + 'static) {
        DURING_RESTORE_WINDOW.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`during_next_restore_window`] hook armed on this thread, if
    /// any. Called by a restore between its two counts of the open work.
    #[inline]
    pub fn run_during_restore_window() {
        if let Some(hook) = DURING_RESTORE_WINDOW.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next snapshot restore on this
    /// thread, once it holds the direct reads off and before it replaces
    /// anything.
    pub fn during_next_restore_refill(hook: impl FnOnce() + 'static) {
        DURING_RESTORE_REFILL.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`during_next_restore_refill`] hook armed on this thread, if
    /// any. Called by a restore before its refill.
    #[inline]
    pub fn run_during_restore_refill() {
        if let Some(hook) = DURING_RESTORE_REFILL.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Runs the [`after_next_commit_epoch`] hook armed on this thread, if
    /// any. Called by the engine's commit.
    #[inline]
    pub fn run_after_commit_epoch() {
        if let Some(hook) = AFTER_EPOCH.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Runs the [`after_next_commit_stamped`] hook armed on this thread, if
    /// any. Called by the engine's commit.
    #[inline]
    pub fn run_after_commit_stamped() {
        if let Some(hook) = AFTER_STAMPED.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Runs the [`after_next_commit_logged`] hook armed on this thread, if
    /// any. Called by the engine's commit.
    #[inline]
    pub fn run_after_commit_logged() {
        if let Some(hook) = AFTER_LOGGED.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run once, inside the next change outside any commit on
    /// this thread (a schema statement, a graph command, an RDF update, a
    /// direct write, a direct graph or index call, an import or an RDF batch
    /// insert), once it holds commits off and before it changes anything.
    pub fn during_next_held_change(hook: impl FnOnce() + 'static) {
        DURING_HELD_CHANGE.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`during_next_held_change`] hook armed on this thread, if
    /// any. Called by the engine once such a change holds commits off.
    #[inline]
    pub fn run_during_held_change() {
        if let Some(hook) = DURING_HELD_CHANGE.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Counts a checkpoint started on the database file at `path` (see
    /// [`checkpoints_started`]). Called by the engine's checkpoint first.
    pub fn count_checkpoint(path: &Path) {
        let mut started = CHECKPOINTS.lock().unwrap_or_else(|e| e.into_inner());
        match started.iter_mut().find(|(file, _)| file == path) {
            Some((_, count)) => *count += 1,
            None => started.push((path.to_path_buf(), 1)),
        }
    }

    /// Runs the [`during_next_checkpoint`] hook armed on this thread, if
    /// any. Called by the engine's checkpoint once it holds commits off.
    #[inline]
    pub fn run_during_checkpoint() {
        if let Some(hook) = DURING_CHECKPOINT.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// The checkpoints started on the database file at `path`, from any
    /// thread, also those that failed.
    #[must_use]
    pub fn checkpoints_started(path: &Path) -> usize {
        CHECKPOINTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(file, _)| file == path)
            .map_or(0, |(_, count)| *count)
    }
}

#[cfg(not(feature = "testing-statement-injection"))]
mod inner {
    use std::path::Path;

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_checkpoint_arm() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_before_first_commit_arming() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_first_commit_arming() {}

    /// No-op when injection is disabled.
    ///
    /// # Errors
    ///
    /// Always succeeds without the test feature.
    #[inline]
    pub fn run_after_data_write() -> Result<(), crate::testing::statement_failure::InjectedFailure>
    {
        Ok(())
    }

    /// Always `false` when injection is disabled.
    #[inline]
    #[must_use]
    pub fn run_change_record() -> bool {
        false
    }

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_commit_epoch() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_commit_written() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_commit_stamped() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_commit_logged() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_backup_state_read() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_backup_segment_copied() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_before_backup_wait() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_checkpoint_write() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_restore_window() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_restore_refill() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_held_change() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_index_build() {}

    /// No-op when injection is disabled.
    pub fn count_checkpoint(_path: &Path) {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_before_checkpoint_hold() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_checkpoint() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_rdf_apply(_step: super::RdfApplyStep) {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_during_load_writes() {}

    /// No-op when injection is disabled.
    #[inline]
    pub fn run_after_graphql_names() {}
}

pub use inner::*;

/// A step of an RDF commit's apply, all while it holds the dataset's apply
/// guard (see `during_next_rdf_apply`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RdfApplyStep {
    /// The guard is taken; nothing is applied yet.
    GuardTaken,
    /// The first change (or run of inserts into one graph) is applied, and
    /// more follow.
    Halfway,
    /// Every change is applied; the overlay entry is not published yet.
    BeforePublish,
}

#[cfg(all(test, feature = "testing-statement-injection"))]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn the_hook_runs_once() {
        let runs = Rc::new(Cell::new(0));
        let counter = Rc::clone(&runs);
        after_next_commit_epoch(move || counter.set(counter.get() + 1));
        run_after_commit_epoch();
        run_after_commit_epoch();
        assert_eq!(runs.get(), 1);
    }

    #[test]
    fn an_rdf_apply_hook_runs_at_its_step_only() {
        let runs = Rc::new(Cell::new(0));
        let counter = Rc::clone(&runs);
        during_next_rdf_apply(RdfApplyStep::Halfway, move || {
            counter.set(counter.get() + 1);
        });
        run_during_rdf_apply(RdfApplyStep::GuardTaken);
        assert_eq!(runs.get(), 0, "another step keeps it armed");
        run_during_rdf_apply(RdfApplyStep::Halfway);
        run_during_rdf_apply(RdfApplyStep::Halfway);
        assert_eq!(runs.get(), 1);
    }

    #[test]
    fn the_hook_belongs_to_the_thread_that_armed_it() {
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&ran);
        after_next_commit_epoch(move || flag.store(true, std::sync::atomic::Ordering::SeqCst));
        std::thread::spawn(run_after_commit_epoch).join().unwrap();
        assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));
        run_after_commit_epoch();
        assert!(ran.load(std::sync::atomic::Ordering::SeqCst));
    }
}
