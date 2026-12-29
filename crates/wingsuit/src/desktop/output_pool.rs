//! Multi-monitor pool routing [`ScreenCapture`], [`InputActuator`], and [`OverlaySurface`]
//! across active compositor outputs while keeping shared `damage_epoch` invalidation in sync.

use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tracing::warn;
use wingsuit_core::{
    Annotation, DesktopAction, Frame, InputActuator, MonitorGeometry, OutputId, OverlaySurface,
    PortError, ScreenCapture, SessionActivity, correlate_stream_output,
};

/// Tuple of port handles returned by [`OutputPool::split`].
pub type SplitPoolHandles<C, A, O> = (
    PooledCapture<C, A, O>,
    PooledActuator<C, A, O>,
    PooledOverlay<C, A, O>,
    OutputPoolController<C, A, O>,
);

/// Portal-reported stream position and logical/pixel size pair passed to [`bind_output_ids`].
pub type StreamBounds = (Option<(i32, i32)>, Option<(u32, u32)>);

type ActuatorSwitchHook<A> = Box<dyn FnMut(&mut A, Option<&MonitorGeometry>) + Send>;
type CaptureSwitchHook<C> = Box<dyn FnMut(&mut C, Option<Arc<AtomicU64>>) + Send>;

/// Capture, actuator, and overlay bundle bound to one compositor output.
#[derive(Debug)]
pub struct OutputBinding<C, A, O> {
    /// Compositor output identifier (e.g., `"DP-1"` or synthetic `"output-0"`).
    pub id: OutputId,
    /// Known monitor logical/physical geometry from compositor IPC, if available.
    pub geometry: Option<MonitorGeometry>,
    /// Capture stream for this output.
    pub capture: C,
    /// Per-output input actuator (e.g., `WaylandVirtualInput`).
    pub actuator: A,
    /// Per-output overlay surface (e.g., `WaylandOverlay`).
    pub overlay: O,
}

/// Capture and overlay bundle for pools sharing a single [`InputActuator`] across outputs.
#[derive(Debug)]
pub struct OutputCaptureOverlay<C, O> {
    /// Compositor output identifier (e.g., `"DP-1"` or synthetic `"output-0"`).
    pub id: OutputId,
    /// Known monitor logical/physical geometry from compositor IPC, if available.
    pub geometry: Option<MonitorGeometry>,
    /// Capture stream for this output.
    pub capture: C,
    /// Per-output overlay surface (e.g., `WaylandOverlay`).
    pub overlay: O,
}

enum PoolActuator<A> {
    PerOutput(Vec<A>),
    Shared(A),
}

struct OutputPoolInner<C, A, O> {
    outputs: Vec<OutputCaptureOverlay<C, O>>,
    actuator: PoolActuator<A>,
    active_idx: Option<usize>,
    damage_epoch: Arc<AtomicU64>,
    on_capture_switch: Option<CaptureSwitchHook<C>>,
    on_actuator_switch: Option<ActuatorSwitchHook<A>>,
}

impl<C, A, O> OutputPoolInner<C, A, O> {
    fn find_index(&self, id: &OutputId) -> Result<usize, PortError> {
        self.outputs
            .iter()
            .position(|entry| &entry.id == id)
            .ok_or_else(|| PortError::new("output_pool", format!("unknown output `{id}`")))
    }

    fn clear_active_overlay(&mut self) -> Result<(), PortError>
    where
        O: OverlaySurface,
    {
        let Some(prev_idx) = self.active_idx else {
            return Ok(());
        };
        if let Some(prev) = self.outputs.get_mut(prev_idx) {
            prev.overlay.clear()?;
        }
        Ok(())
    }

    fn switch_to_index(&mut self, prev_idx: Option<usize>, target_idx: usize) {
        self.active_idx = Some(target_idx);
        self.notify_capture_switch(prev_idx, target_idx);
        self.notify_actuator_switch(target_idx);
    }

    fn notify_capture_switch(&mut self, prev_idx: Option<usize>, target_idx: usize) {
        let Some(mut hook) = self.on_capture_switch.take() else {
            return;
        };
        if let Some(old_idx) = prev_idx
            && let Some(old_entry) = self.outputs.get_mut(old_idx)
        {
            hook(&mut old_entry.capture, None);
        }
        if let Some(new_entry) = self.outputs.get_mut(target_idx) {
            hook(&mut new_entry.capture, Some(Arc::clone(&self.damage_epoch)));
        }
        self.on_capture_switch = Some(hook);
    }

    fn notify_actuator_switch(&mut self, target_idx: usize) {
        let geometry = self
            .outputs
            .get(target_idx)
            .and_then(|entry| entry.geometry.clone());
        let Some(mut hook) = self.on_actuator_switch.take() else {
            return;
        };
        if let Ok(actuator) = self.active_actuator_mut() {
            hook(actuator, geometry.as_ref());
        }
        self.on_actuator_switch = Some(hook);
    }

    fn active_output_mut(&mut self) -> Result<&mut OutputCaptureOverlay<C, O>, PortError> {
        let idx = self
            .active_idx
            .ok_or_else(|| PortError::new("output_pool", "no active output in pool"))?;
        self.outputs
            .get_mut(idx)
            .ok_or_else(|| PortError::new("output_pool", "active output index out of bounds"))
    }

    fn active_actuator_mut(&mut self) -> Result<&mut A, PortError> {
        let idx = self
            .active_idx
            .ok_or_else(|| PortError::new("output_pool", "no active output in pool"))?;
        match &mut self.actuator {
            PoolActuator::PerOutput(actuators) => actuators
                .get_mut(idx)
                .ok_or_else(|| PortError::new("output_pool", "active output actuator missing")),
            PoolActuator::Shared(actuator) => Ok(actuator),
        }
    }
}

fn lock_inner<C, A, O>(
    inner: &Mutex<OutputPoolInner<C, A, O>>,
) -> Result<MutexGuard<'_, OutputPoolInner<C, A, O>>, PortError> {
    inner
        .lock()
        .map_err(|_| PortError::new("output_pool", "output pool lock poisoned"))
}

/// Shared multi-monitor pool managing active output routing for capture, input, and overlays.
pub struct OutputPool<C, A, O> {
    inner: Arc<Mutex<OutputPoolInner<C, A, O>>>,
    damage_epoch: Arc<AtomicU64>,
}

impl<C, A, O> Clone for OutputPool<C, A, O> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            damage_epoch: Arc::clone(&self.damage_epoch),
        }
    }
}

impl<C, A, O> fmt::Debug for OutputPool<C, A, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutputPool")
            .field("damage_epoch", &self.damage_epoch.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl<C, A, O> OutputPool<C, A, O> {
    /// Creates a multi-output pool with dedicated per-output [`InputActuator`] instances
    /// (e.g., `WaylandVirtualInput`).
    pub fn new(entries: Vec<OutputBinding<C, A, O>>) -> Self {
        let mut outputs = Vec::with_capacity(entries.len());
        let mut actuators = Vec::with_capacity(entries.len());
        for entry in entries {
            outputs.push(OutputCaptureOverlay {
                id: entry.id,
                geometry: entry.geometry,
                capture: entry.capture,
                overlay: entry.overlay,
            });
            actuators.push(entry.actuator);
        }
        let active_idx = (!outputs.is_empty()).then_some(0);
        let damage_epoch = Arc::new(AtomicU64::new(0));
        Self {
            inner: Arc::new(Mutex::new(OutputPoolInner {
                outputs,
                actuator: PoolActuator::PerOutput(actuators),
                active_idx,
                damage_epoch: Arc::clone(&damage_epoch),
                on_capture_switch: None,
                on_actuator_switch: None,
            })),
            damage_epoch,
        }
    }

    /// Creates a multi-output pool sharing one [`InputActuator`] across all outputs
    /// (e.g., a single `EisInputActuator` or `DryRunNoopActuator`).
    pub fn with_shared_actuator(entries: Vec<OutputCaptureOverlay<C, O>>, actuator: A) -> Self {
        let active_idx = (!entries.is_empty()).then_some(0);
        let damage_epoch = Arc::new(AtomicU64::new(0));
        Self {
            inner: Arc::new(Mutex::new(OutputPoolInner {
                outputs: entries,
                actuator: PoolActuator::Shared(actuator),
                active_idx,
                damage_epoch: Arc::clone(&damage_epoch),
                on_capture_switch: None,
                on_actuator_switch: None,
            })),
            damage_epoch,
        }
    }

    /// Registers a hook invoked whenever the active output changes (and immediately for the
    /// initial active output), bridging the active capture's `damage_epoch` to the shared pool
    /// counter (`Some(epoch)` when active, `None` when deactivated).
    #[must_use]
    pub fn with_capture_switch_hook(
        self,
        hook: impl FnMut(&mut C, Option<Arc<AtomicU64>>) + Send + 'static,
    ) -> Self {
        if let Ok(mut inner) = self.inner.lock() {
            inner.on_capture_switch = Some(Box::new(hook));
            if let Some(idx) = inner.active_idx {
                inner.notify_capture_switch(None, idx);
            }
        }
        self
    }

    /// Registers a hook invoked whenever the active output changes (and immediately for the
    /// initial active output), allowing shared actuators like EIS to update target geometry.
    #[must_use]
    pub fn with_actuator_switch_hook(
        self,
        hook: impl FnMut(&mut A, Option<&MonitorGeometry>) + Send + 'static,
    ) -> Self {
        if let Ok(mut inner) = self.inner.lock() {
            inner.on_actuator_switch = Some(Box::new(hook));
            if let Some(idx) = inner.active_idx {
                inner.notify_actuator_switch(idx);
            }
        }
        self
    }

    /// Returns a [`ScreenCapture`] handle forwarding to the active output.
    #[must_use]
    pub fn capture(&self) -> PooledCapture<C, A, O> {
        PooledCapture {
            inner: Arc::clone(&self.inner),
            damage_epoch: Arc::clone(&self.damage_epoch),
        }
    }

    /// Returns an [`InputActuator`] handle forwarding to the active output's actuator.
    #[must_use]
    pub fn actuator(&self) -> PooledActuator<C, A, O> {
        PooledActuator {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Returns an [`OverlaySurface`] handle forwarding to the active output's overlay.
    #[must_use]
    pub fn overlay(&self) -> PooledOverlay<C, A, O> {
        PooledOverlay {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Returns a lightweight control handle for inspecting outputs and switching active monitor.
    #[must_use]
    pub fn controller(&self) -> OutputPoolController<C, A, O> {
        OutputPoolController {
            inner: Arc::clone(&self.inner),
            damage_epoch: Arc::clone(&self.damage_epoch),
        }
    }

    /// Splits the pool into independent [`ScreenCapture`], [`InputActuator`], [`OverlaySurface`],
    /// and [`OutputPoolController`] handles.
    #[must_use]
    pub fn split(&self) -> SplitPoolHandles<C, A, O> {
        (
            self.capture(),
            self.actuator(),
            self.overlay(),
            self.controller(),
        )
    }

    /// Number of outputs in the pool.
    #[must_use]
    pub fn len(&self) -> usize {
        self.controller().len()
    }

    /// Returns `true` when the pool contains no outputs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.controller().is_empty()
    }

    /// Ordered list of output identifiers registered in the pool.
    #[must_use]
    pub fn output_ids(&self) -> Vec<OutputId> {
        self.controller().output_ids()
    }

    /// Currently active output identifier, if any.
    #[must_use]
    pub fn active_output(&self) -> Option<OutputId> {
        self.controller().active_output()
    }

    /// Currently active monitor geometry, if known.
    #[must_use]
    pub fn active_geometry(&self) -> Option<MonitorGeometry> {
        self.controller().active_geometry()
    }

    /// Shared damage epoch counter bumped whenever the active output switches.
    #[must_use]
    pub fn damage_epoch(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.damage_epoch)
    }

    /// Switches the active output to `id`, clearing the previously active overlay and bumping
    /// `damage_epoch` when switching to a different monitor.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] without mutating state if `id` is unknown, the pool lock is poisoned,
    /// or clearing the previous overlay fails.
    pub fn select_active(&self, id: &OutputId) -> Result<(), PortError>
    where
        O: OverlaySurface,
    {
        self.controller().select_active(id)
    }

    /// Captures one [`Frame`] from every healthy output in the pool (for visual monitor selection).
    ///
    /// Individual failing streams are logged and skipped so one transient capture failure does
    /// not block routing across remaining healthy monitors; returns `Err` only if the pool is
    /// empty or every stream fails.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the pool lock is poisoned, the pool is empty, or every output
    /// capture fails.
    pub fn capture_thumbnails(&self) -> Result<Vec<(OutputId, Frame)>, PortError>
    where
        C: ScreenCapture,
    {
        self.controller().capture_thumbnails()
    }
}

/// Cloneable control handle for querying and switching the active output of an [`OutputPool`].
pub struct OutputPoolController<C, A, O> {
    inner: Arc<Mutex<OutputPoolInner<C, A, O>>>,
    damage_epoch: Arc<AtomicU64>,
}

impl<C, A, O> Clone for OutputPoolController<C, A, O> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            damage_epoch: Arc::clone(&self.damage_epoch),
        }
    }
}

impl<C, A, O> fmt::Debug for OutputPoolController<C, A, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutputPoolController")
            .field("damage_epoch", &self.damage_epoch.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl<C, A, O> OutputPoolController<C, A, O> {
    /// Number of outputs in the pool.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.lock().map_or(0, |inner| inner.outputs.len())
    }

    /// Returns `true` when the pool contains no outputs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Ordered list of output identifiers registered in the pool.
    #[must_use]
    pub fn output_ids(&self) -> Vec<OutputId> {
        self.inner.lock().map_or_else(
            |_| Vec::new(),
            |inner| inner.outputs.iter().map(|entry| entry.id.clone()).collect(),
        )
    }

    /// Currently active output identifier, if any.
    #[must_use]
    pub fn active_output(&self) -> Option<OutputId> {
        self.inner.lock().ok().and_then(|inner| {
            inner
                .active_idx
                .and_then(|idx| inner.outputs.get(idx))
                .map(|entry| entry.id.clone())
        })
    }

    /// Currently active monitor geometry, if known.
    #[must_use]
    pub fn active_geometry(&self) -> Option<MonitorGeometry> {
        self.inner.lock().ok().and_then(|inner| {
            inner
                .active_idx
                .and_then(|idx| inner.outputs.get(idx))
                .and_then(|entry| entry.geometry.clone())
        })
    }

    /// Shared damage epoch counter bumped with [`Ordering::Release`] on output switches.
    #[must_use]
    pub fn damage_epoch(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.damage_epoch)
    }

    /// Switches the active output to `id`.
    ///
    /// Returns [`PortError`] without mutating state if `id` is unknown. When switching to a
    /// different output, clears the previously active overlay before updating the active index
    /// and increments `damage_epoch` with [`Ordering::Release`] so `SpeculativeScreenCapture`
    /// invalidates any stale prefetched frame from the previous monitor.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if `id` is unknown, the lock is poisoned, or clearing the previous
    /// overlay fails.
    pub fn select_active(&self, id: &OutputId) -> Result<(), PortError>
    where
        O: OverlaySurface,
    {
        let mut inner = lock_inner(&self.inner)?;
        let target_idx = inner.find_index(id)?;
        if inner.active_idx == Some(target_idx) {
            return Ok(());
        }
        inner.clear_active_overlay()?;
        let prev_idx = inner.active_idx;
        inner.switch_to_index(prev_idx, target_idx);
        self.damage_epoch.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Captures one [`Frame`] from every healthy output in the pool without holding the mutex
    /// across `.await`.
    ///
    /// Logs and skips individual failing streams so routing can proceed with the remaining
    /// healthy outputs; returns `Err` only if the pool is empty or every stream fails.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the pool lock is poisoned, the pool is empty, or every capture
    /// stream fails.
    pub fn capture_thumbnails(&self) -> Result<Vec<(OutputId, Frame)>, PortError>
    where
        C: ScreenCapture,
    {
        let mut inner = lock_inner(&self.inner)?;
        if inner.outputs.is_empty() {
            return Err(PortError::new("output_pool", "no outputs in pool"));
        }
        let mut thumbnails = Vec::with_capacity(inner.outputs.len());
        let mut last_err: Option<PortError> = None;
        for entry in &mut inner.outputs {
            match entry.capture.next_frame() {
                Ok(frame) => thumbnails.push((entry.id.clone(), frame)),
                Err(err) => {
                    warn!(
                        output = entry.id.as_str(),
                        error = %err,
                        "skipping thumbnail capture for failing stream"
                    );
                    last_err = Some(err);
                }
            }
        }
        if thumbnails.is_empty()
            && let Some(err) = last_err
        {
            return Err(err);
        }
        Ok(thumbnails)
    }
}

/// [`ScreenCapture`] handle routing capture calls to the pool's active output.
pub struct PooledCapture<C, A, O> {
    inner: Arc<Mutex<OutputPoolInner<C, A, O>>>,
    damage_epoch: Arc<AtomicU64>,
}

impl<C, A, O> Clone for PooledCapture<C, A, O> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            damage_epoch: Arc::clone(&self.damage_epoch),
        }
    }
}

impl<C, A, O> fmt::Debug for PooledCapture<C, A, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledCapture")
            .field("damage_epoch", &self.damage_epoch.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl<C, A, O> PooledCapture<C, A, O> {
    /// Returns the shared pool `damage_epoch` counter for `SpeculativeScreenCapture` invalidation.
    #[must_use]
    pub fn damage_epoch(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.damage_epoch)
    }
}

impl<C: ScreenCapture, A, O> ScreenCapture for PooledCapture<C, A, O> {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        let mut inner = lock_inner(&self.inner)?;
        inner.active_output_mut()?.capture.next_frame()
    }
}

/// [`InputActuator`] handle routing actions to the pool's active output (or shared actuator).
pub struct PooledActuator<C, A, O> {
    inner: Arc<Mutex<OutputPoolInner<C, A, O>>>,
}

impl<C, A, O> Clone for PooledActuator<C, A, O> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<C, A, O> fmt::Debug for PooledActuator<C, A, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledActuator").finish_non_exhaustive()
    }
}

impl<C, A: InputActuator, O> InputActuator for PooledActuator<C, A, O> {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        let mut inner = lock_inner(&self.inner)?;
        inner.active_actuator_mut()?.execute(action)
    }
}

/// [`OverlaySurface`] handle routing overlay rendering and clearing to the pool's active output.
pub struct PooledOverlay<C, A, O> {
    inner: Arc<Mutex<OutputPoolInner<C, A, O>>>,
}

impl<C, A, O> Clone for PooledOverlay<C, A, O> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<C, A, O> fmt::Debug for PooledOverlay<C, A, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledOverlay").finish_non_exhaustive()
    }
}

impl<C, A, O: OverlaySurface> OverlaySurface for PooledOverlay<C, A, O> {
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        let mut inner = lock_inner(&self.inner)?;
        inner.active_output_mut()?.overlay.render(annotations)
    }

    fn clear(&mut self) -> Result<(), PortError> {
        let mut inner = lock_inner(&self.inner)?;
        inner.active_output_mut()?.overlay.clear()
    }

    fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
        let mut inner = lock_inner(&self.inner)?;
        inner.active_output_mut()?.overlay.set_activity(activity)
    }

    fn render_with_activity(
        &mut self,
        annotations: &[Annotation],
        activity: SessionActivity,
    ) -> Result<(), PortError> {
        let mut inner = lock_inner(&self.inner)?;
        inner
            .active_output_mut()?
            .overlay
            .render_with_activity(annotations, activity)
    }
}

/// Correlates portal stream geometries `(position, size)` against compositor `outputs`,
/// falling back to unique synthetic `output-0`, `output-1`, ... identifiers when compositor IPC
/// is unavailable or a stream cannot be uniquely correlated.
pub fn bind_output_ids(
    outputs: &[MonitorGeometry],
    geometries: &[StreamBounds],
) -> Vec<(OutputId, Option<MonitorGeometry>)> {
    let mut used = HashSet::with_capacity(geometries.len());
    let mut resolved: Vec<Option<(OutputId, Option<MonitorGeometry>)>> =
        Vec::with_capacity(geometries.len());

    for &(pos, size) in geometries {
        let matched = correlate_stream_output(outputs, pos, size)
            .filter(|geom| used.insert(geom.id.clone()))
            .map(|geom| (geom.id.clone(), Some(geom.clone())));
        resolved.push(matched);
    }

    resolved
        .into_iter()
        .enumerate()
        .map(|(idx, entry)| {
            entry.unwrap_or_else(|| {
                let id = synthetic_output_id(idx, &used);
                used.insert(id.clone());
                (id, None)
            })
        })
        .collect()
}

fn synthetic_output_id(index: usize, used: &HashSet<OutputId>) -> OutputId {
    let mut candidate_num = index;
    loop {
        if let Some(id) = OutputId::new(format!("output-{candidate_num}"))
            && !used.contains(&id)
        {
            return id;
        }
        candidate_num = candidate_num.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use wingsuit_core::{OutputTransform, ViewportPoint};

    use super::*;

    struct TaggedCapture {
        tag: &'static str,
        width: u32,
        height: u32,
    }

    impl ScreenCapture for TaggedCapture {
        fn next_frame(&mut self) -> Result<Frame, PortError> {
            Ok(Frame {
                width: self.width,
                height: self.height,
                timestamp_ms: 1,
                encoded_bytes: self.tag.as_bytes().to_vec(),
                mime_type: "image/jpeg".into(),
                cursor: None,
                damage: vec![],
            })
        }
    }

    #[derive(Default)]
    struct TaggedActuator {
        tag: &'static str,
        actions: Arc<Mutex<Vec<(&'static str, DesktopAction)>>>,
    }

    impl InputActuator for TaggedActuator {
        fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
            self.actions
                .lock()
                .expect("actions lock")
                .push((self.tag, action.clone()));
            Ok(())
        }
    }

    #[derive(Default)]
    struct RecordingOverlay {
        renders: usize,
        clears: usize,
        last_annotations: Vec<Annotation>,
        activities: Vec<SessionActivity>,
    }

    impl OverlaySurface for RecordingOverlay {
        fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
            self.renders += 1;
            self.last_annotations = annotations.to_vec();
            Ok(())
        }

        fn clear(&mut self) -> Result<(), PortError> {
            self.clears += 1;
            self.last_annotations.clear();
            Ok(())
        }

        fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
            self.activities.push(activity);
            Ok(())
        }
    }

    fn monitor(name: &str, x: i32, width: u32, height: u32) -> MonitorGeometry {
        MonitorGeometry {
            id: OutputId::new(name).expect("valid output id"),
            logical_x: x,
            logical_y: 0,
            logical_width: width,
            logical_height: height,
            physical_width: width,
            physical_height: height,
            scale_milli: 1000,
            transform: OutputTransform::Normal,
        }
    }

    fn make_two_output_pool(
        actions: &Arc<Mutex<Vec<(&'static str, DesktopAction)>>>,
    ) -> (
        OutputPool<TaggedCapture, TaggedActuator, RecordingOverlay>,
        OutputId,
        OutputId,
    ) {
        let dp1 = OutputId::new("DP-1").expect("id");
        let dp2 = OutputId::new("DP-2").expect("id");
        let pool = OutputPool::new(vec![
            OutputBinding {
                id: dp1.clone(),
                geometry: Some(monitor("DP-1", 0, 1920, 1080)),
                capture: TaggedCapture {
                    tag: "frame-dp1",
                    width: 1920,
                    height: 1080,
                },
                actuator: TaggedActuator {
                    tag: "act-dp1",
                    actions: Arc::clone(actions),
                },
                overlay: RecordingOverlay::default(),
            },
            OutputBinding {
                id: dp2.clone(),
                geometry: Some(monitor("DP-2", 1920, 2560, 1440)),
                capture: TaggedCapture {
                    tag: "frame-dp2",
                    width: 2560,
                    height: 1440,
                },
                actuator: TaggedActuator {
                    tag: "act-dp2",
                    actions: Arc::clone(actions),
                },
                overlay: RecordingOverlay::default(),
            },
        ]);
        (pool, dp1, dp2)
    }

    fn exercise_active_output(
        capture: &mut impl ScreenCapture,
        actuator: &mut impl InputActuator,
        expected_frame: &[u8],
    ) {
        assert_eq!(
            capture.next_frame().expect("frame").encoded_bytes,
            expected_frame
        );
        actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect("act");
    }

    fn assert_pool_initial_state(
        controller: &OutputPoolController<TaggedCapture, TaggedActuator, RecordingOverlay>,
        dp1: &OutputId,
        dp2: &OutputId,
    ) {
        assert_eq!(
            (
                controller.len(),
                controller.is_empty(),
                controller.output_ids(),
                controller.active_output(),
                controller.damage_epoch().load(Ordering::Acquire),
            ),
            (
                2,
                false,
                vec![dp1.clone(), dp2.clone()],
                Some(dp1.clone()),
                0
            )
        );
    }

    fn assert_overlay_counts(
        pool: &OutputPool<TaggedCapture, TaggedActuator, RecordingOverlay>,
        expected: [(usize, usize); 2],
    ) {
        let inner = lock_inner(&pool.inner).expect("inner lock");
        let actual = [
            (
                inner.outputs[0].overlay.renders,
                inner.outputs[0].overlay.clears,
            ),
            (
                inner.outputs[1].overlay.renders,
                inner.outputs[1].overlay.clears,
            ),
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn switching_active_output_routes_ports_clears_previous_and_bumps_damage_epoch() {
        let actions = Arc::new(Mutex::new(Vec::new()));
        let (pool, dp1, dp2) = make_two_output_pool(&actions);

        let (mut capture, mut actuator, mut overlay, controller) = pool.split();
        let epoch = capture.damage_epoch();
        assert_pool_initial_state(&controller, &dp1, &dp2);

        exercise_active_output(&mut capture, &mut actuator, b"frame-dp1");
        overlay
            .render(&[Annotation::TextBanner {
                text: "on dp1".into(),
            }])
            .expect("render dp1");

        // Switching to DP-2 clears DP-1's overlay and increments damage_epoch;
        // a no-op switch to the same output does not bump damage_epoch or clear.
        controller.select_active(&dp2).expect("switch to dp2");
        controller.select_active(&dp2).expect("noop switch to dp2");
        assert_eq!(
            (
                controller.active_output(),
                controller.active_geometry().map(|g| g.logical_width),
                epoch.load(Ordering::Acquire),
            ),
            (Some(dp2), Some(2560), 1)
        );

        exercise_active_output(&mut capture, &mut actuator, b"frame-dp2");
        overlay.clear().expect("clear dp2");

        let recorded_actions = actions.lock().expect("actions lock");
        assert_eq!(
            recorded_actions
                .iter()
                .map(|(tag, _)| *tag)
                .collect::<Vec<_>>(),
            vec!["act-dp1", "act-dp2"]
        );
        drop(recorded_actions);

        assert_overlay_counts(&pool, [(1, 1), (0, 1)]);
    }

    #[test]
    fn unknown_output_returns_error_without_mutating_state() {
        let dp1 = OutputId::new("DP-1").expect("id");
        let unknown = OutputId::new("HDMI-A-9").expect("id");
        let pool = OutputPool::new(vec![OutputBinding {
            id: dp1.clone(),
            geometry: Some(monitor("DP-1", 0, 1920, 1080)),
            capture: TaggedCapture {
                tag: "frame-dp1",
                width: 1920,
                height: 1080,
            },
            actuator: TaggedActuator::default(),
            overlay: RecordingOverlay::default(),
        }]);

        let controller = pool.controller();
        let err = controller
            .select_active(&unknown)
            .expect_err("unknown output must fail");
        assert!(err.message.contains("HDMI-A-9"));
        assert_eq!(controller.active_output(), Some(dp1));
        assert_eq!(controller.damage_epoch().load(Ordering::Acquire), 0);

        let inner = lock_inner(&pool.inner).expect("inner lock");
        assert_eq!(inner.outputs[0].overlay.clears, 0);
    }

    #[test]
    fn shared_actuator_mode_routes_all_outputs_and_notifies_geometry_switch() {
        let dp1 = OutputId::new("DP-1").expect("id");
        let dp2 = OutputId::new("DP-2").expect("id");
        let actions = Arc::new(Mutex::new(Vec::new()));
        let seen_geometries = Arc::new(Mutex::new(Vec::new()));
        let hook_geometries = Arc::clone(&seen_geometries);

        let pool = OutputPool::with_shared_actuator(
            vec![
                OutputCaptureOverlay {
                    id: dp1.clone(),
                    geometry: Some(monitor("DP-1", 0, 1920, 1080)),
                    capture: TaggedCapture {
                        tag: "frame-dp1",
                        width: 1920,
                        height: 1080,
                    },
                    overlay: RecordingOverlay::default(),
                },
                OutputCaptureOverlay {
                    id: dp2.clone(),
                    geometry: Some(monitor("DP-2", 1920, 2560, 1440)),
                    capture: TaggedCapture {
                        tag: "frame-dp2",
                        width: 2560,
                        height: 1440,
                    },
                    overlay: RecordingOverlay::default(),
                },
            ],
            TaggedActuator {
                tag: "shared-eis",
                actions: Arc::clone(&actions),
            },
        )
        .with_actuator_switch_hook(move |_actuator, geom| {
            hook_geometries
                .lock()
                .expect("geom lock")
                .push(geom.map(|g| g.id.clone()));
        });

        let (_capture, mut actuator, _overlay, controller) = pool.split();
        actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect("act on dp1");
        controller.select_active(&dp2).expect("switch to dp2");
        actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect("act on dp2");

        let recorded_actions = actions.lock().expect("actions lock");
        assert_eq!(recorded_actions.len(), 2);
        assert_eq!(recorded_actions[0].0, "shared-eis");
        assert_eq!(recorded_actions[1].0, "shared-eis");

        let geometries = seen_geometries.lock().expect("geom lock");
        assert_eq!(geometries.as_slice(), &[Some(dp1), Some(dp2)]);
    }

    #[test]
    fn capture_thumbnails_returns_frames_for_every_output() {
        let dp1 = OutputId::new("DP-1").expect("id");
        let dp2 = OutputId::new("DP-2").expect("id");
        let pool = OutputPool::with_shared_actuator(
            vec![
                OutputCaptureOverlay {
                    id: dp1.clone(),
                    geometry: None,
                    capture: TaggedCapture {
                        tag: "thumb-1",
                        width: 1280,
                        height: 720,
                    },
                    overlay: RecordingOverlay::default(),
                },
                OutputCaptureOverlay {
                    id: dp2.clone(),
                    geometry: None,
                    capture: TaggedCapture {
                        tag: "thumb-2",
                        width: 1920,
                        height: 1080,
                    },
                    overlay: RecordingOverlay::default(),
                },
            ],
            TaggedActuator::default(),
        );

        pool.select_active(&dp2).expect("switch");
        let thumbs = pool.capture_thumbnails().expect("thumbnails");
        assert_eq!(thumbs.len(), 2);
        assert_eq!(thumbs[0].0, dp1);
        assert_eq!(thumbs[0].1.encoded_bytes, b"thumb-1");
        assert_eq!(thumbs[1].0, dp2);
        assert_eq!(thumbs[1].1.encoded_bytes, b"thumb-2");
    }

    #[test]
    fn bind_output_ids_correlates_monitors_and_falls_back_to_unique_synthetic_ids() {
        let outputs = vec![
            monitor("DP-1", 0, 1920, 1080),
            monitor("DP-2", 1920, 2560, 1440),
        ];

        // Correlated out-of-order streams.
        let correlated = bind_output_ids(
            &outputs,
            &[
                (Some((1920, 0)), Some((2560, 1440))),
                (Some((0, 0)), Some((1920, 1080))),
            ],
        );
        assert_eq!(correlated[0].0.as_str(), "DP-2");
        assert_eq!(correlated[1].0.as_str(), "DP-1");
        assert!(correlated[0].1.is_some() && correlated[1].1.is_some());

        // No compositor IPC -> unique synthetic IDs.
        let synthetic = bind_output_ids(&[], &[(None, Some((1920, 1080))), (None, None)]);
        assert_eq!(synthetic[0].0.as_str(), "output-0");
        assert_eq!(synthetic[1].0.as_str(), "output-1");
        assert!(synthetic[0].1.is_none() && synthetic[1].1.is_none());
    }

    #[test]
    fn bind_output_ids_avoids_duplicate_ids_and_synthetic_collisions() {
        let with_synthetic_name = vec![monitor("output-0", 0, 1920, 1080)];
        let deduped = bind_output_ids(
            &with_synthetic_name,
            &[
                (Some((9999, 9999)), Some((800, 600))),
                (Some((0, 0)), Some((1920, 1080))),
                (Some((0, 0)), Some((1920, 1080))),
            ],
        );
        let unique: HashSet<_> = deduped.iter().map(|(id, _)| id.clone()).collect();
        assert_eq!(unique.len(), 3);
        assert_eq!(deduped[1].0.as_str(), "output-0");
        assert!(deduped[1].1.is_some());
        assert!(deduped[0].1.is_none() && deduped[2].1.is_none());
    }

    struct FallibleCapture {
        tag: &'static str,
        fail: bool,
    }

    impl ScreenCapture for FallibleCapture {
        fn next_frame(&mut self) -> Result<Frame, PortError> {
            if self.fail {
                return Err(PortError::new("capture", format!("{} timed out", self.tag)));
            }
            Ok(Frame {
                width: 1280,
                height: 720,
                timestamp_ms: 1,
                encoded_bytes: self.tag.as_bytes().to_vec(),
                mime_type: "image/jpeg".into(),
                cursor: None,
                damage: vec![],
            })
        }
    }

    #[test]
    fn capture_thumbnails_tolerates_partial_stream_failure_and_errors_when_all_fail() {
        let dp1 = OutputId::new("DP-1").expect("id");
        let dp2 = OutputId::new("DP-2").expect("id");
        let partial = OutputPool::with_shared_actuator(
            vec![
                OutputCaptureOverlay {
                    id: dp1.clone(),
                    geometry: None,
                    capture: FallibleCapture {
                        tag: "bad-1",
                        fail: true,
                    },
                    overlay: RecordingOverlay::default(),
                },
                OutputCaptureOverlay {
                    id: dp2.clone(),
                    geometry: None,
                    capture: FallibleCapture {
                        tag: "good-2",
                        fail: false,
                    },
                    overlay: RecordingOverlay::default(),
                },
            ],
            TaggedActuator::default(),
        );

        let thumbs = partial.capture_thumbnails().expect("healthy stream kept");
        assert_eq!(thumbs.len(), 1);
        assert_eq!(thumbs[0].0, dp2);
        assert_eq!(thumbs[0].1.encoded_bytes, b"good-2");

        let all_failing = OutputPool::with_shared_actuator(
            vec![OutputCaptureOverlay {
                id: dp1,
                geometry: None,
                capture: FallibleCapture {
                    tag: "bad-all",
                    fail: true,
                },
                overlay: RecordingOverlay::default(),
            }],
            TaggedActuator::default(),
        );
        let err = all_failing
            .capture_thumbnails()
            .expect_err("all failing streams must error");
        assert!(err.message.contains("bad-all timed out"));
    }

    #[test]
    fn capture_switch_hook_bridges_initial_and_switched_capture_epochs() {
        type CaptureEpochEvents = Arc<Mutex<Vec<(&'static str, Option<Arc<AtomicU64>>)>>>;

        let dp1 = OutputId::new("DP-1").expect("id");
        let dp2 = OutputId::new("DP-2").expect("id");
        let events: CaptureEpochEvents = Arc::new(Mutex::new(Vec::new()));
        let hook_events = Arc::clone(&events);

        let pool = OutputPool::with_shared_actuator(
            vec![
                OutputCaptureOverlay {
                    id: dp1,
                    geometry: None,
                    capture: TaggedCapture {
                        tag: "cap-1",
                        width: 1920,
                        height: 1080,
                    },
                    overlay: RecordingOverlay::default(),
                },
                OutputCaptureOverlay {
                    id: dp2.clone(),
                    geometry: None,
                    capture: TaggedCapture {
                        tag: "cap-2",
                        width: 2560,
                        height: 1440,
                    },
                    overlay: RecordingOverlay::default(),
                },
            ],
            TaggedActuator::default(),
        )
        .with_capture_switch_hook(move |capture, epoch| {
            hook_events
                .lock()
                .expect("events lock")
                .push((capture.tag, epoch));
        });

        let expected = pool.damage_epoch();
        pool.select_active(&dp2).expect("switch to dp2");
        pool.select_active(&dp2).expect("noop switch to dp2");

        let recorded = events.lock().expect("events lock");
        let summary: Vec<(&'static str, bool)> = recorded
            .iter()
            .map(|(tag, epoch)| {
                (
                    *tag,
                    epoch.as_ref().is_some_and(|e| Arc::ptr_eq(e, &expected)),
                )
            })
            .collect();
        assert_eq!(
            summary.as_slice(),
            &[("cap-1", true), ("cap-1", false), ("cap-2", true)]
        );
    }

    #[test]
    fn pooled_overlay_forwards_set_activity_to_active_output() {
        let actions = Arc::new(Mutex::new(Vec::new()));
        let (pool, _dp1, dp2) = make_two_output_pool(&actions);
        let (_capture, _actuator, mut overlay, controller) = pool.split();

        overlay
            .set_activity(SessionActivity::Thinking)
            .expect("set activity on dp1");
        controller.select_active(&dp2).expect("switch to dp2");
        overlay
            .set_activity(SessionActivity::Working)
            .expect("set activity on dp2");
        overlay
            .render_with_activity(
                &[Annotation::TextBanner {
                    text: "done".into(),
                }],
                SessionActivity::Idle,
            )
            .expect("render_with_activity on dp2");

        let inner = lock_inner(&pool.inner).expect("inner lock");
        assert_eq!(
            inner.outputs[0].overlay.activities,
            vec![SessionActivity::Thinking]
        );
        assert_eq!(
            inner.outputs[1].overlay.activities,
            vec![SessionActivity::Working, SessionActivity::Idle]
        );
        assert_eq!(inner.outputs[1].overlay.renders, 1);
    }
}
