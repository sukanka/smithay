use calloop::generic::Generic;
use calloop::{EventSource, Interest, Mode, Poll, PostAction, Readiness, Token, TokenFactory};
use drm::control::Device;
use std::sync::{Mutex, Weak};
use std::{
    io,
    os::unix::io::{AsFd, BorrowedFd, OwnedFd},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::backend::drm::{DrmDeviceFd, WeakDrmDeviceFd};
use crate::backend::renderer::sync::{Fence, Interrupted};
use crate::wayland::compositor::{Blocker, BlockerState};

#[cfg(all(test, feature = "backend_vulkan"))]
#[path = "sync_point_tests.rs"]
mod tests;

#[derive(Debug)]
pub(super) struct DrmTimelineInner {
    timeline_fd: OwnedFd,
    dev_ctx: Mutex<DrmTimelineDeviceSpecific>,
}

impl DrmTimelineInner {
    pub(super) fn update_device(&self, device: &DrmDeviceFd) -> io::Result<()> {
        let mut ctx = self.dev_ctx.lock().unwrap();
        let mut new = DrmTimelineDeviceSpecific::import(self.timeline_fd.as_fd(), device)?;
        for (point, eventfd) in ctx
            .event_fds
            .iter()
            .flat_map(|(p, fd)| fd.upgrade().map(|fd| (p, fd)))
        {
            device.syncobj_eventfd(new.syncobj, *point, eventfd.as_fd(), false)?;
            new.event_fds.push((*point, Arc::downgrade(&eventfd)));
        }
        *ctx = new;
        Ok(())
    }

    pub(super) fn invalidate(&self) {
        self.dev_ctx.lock().unwrap().invalidate()
    }
}

#[derive(Debug)]
struct DrmTimelineDeviceSpecific {
    device: WeakDrmDeviceFd,
    syncobj: drm::control::syncobj::Handle,
    /// A binary container for converting between timeline points and sync files. Replacing
    /// its payload does not change fences already exported or transferred to the timeline.
    scratch: Option<drm::control::syncobj::Handle>,
    event_fds: Vec<(u64, Weak<OwnedFd>)>,
}

impl DrmTimelineDeviceSpecific {
    fn import(fd: BorrowedFd<'_>, device: &DrmDeviceFd) -> io::Result<Self> {
        let syncobj = device.fd_to_syncobj(fd, false)?;
        Ok(DrmTimelineDeviceSpecific {
            device: device.downgrade(),
            syncobj,
            scratch: None,
            event_fds: Vec::new(),
        })
    }

    fn with_scratch<T>(
        &mut self,
        operation: impl FnOnce(
            &DrmDeviceFd,
            drm::control::syncobj::Handle,
            drm::control::syncobj::Handle,
        ) -> io::Result<T>,
    ) -> io::Result<T> {
        let device = self
            .device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?;
        let scratch = if let Some(scratch) = self.scratch {
            scratch
        } else {
            let scratch = device.create_syncobj(false)?;
            self.scratch = Some(scratch);
            scratch
        };

        // The caller holds dev_ctx throughout the replacement and subsequent export/transfer.
        // A failed replacement must never expose the previous payload on a later operation.
        let result = operation(&device, self.syncobj, scratch);
        if result.is_err() {
            self.scratch = None;
            let _ = device.destroy_syncobj(scratch);
        }
        result
    }

    fn destroy_syncobjs(&mut self) {
        if let Some(device) = self.device.upgrade() {
            if let Some(scratch) = self.scratch.take() {
                let _ = device.destroy_syncobj(scratch);
            }
            let _ = device.destroy_syncobj(self.syncobj);
        }
        self.scratch = None;
        self.device = WeakDrmDeviceFd::new();
    }

    fn invalidate(&mut self) {
        self.destroy_syncobjs();
        // trigger event fds
        for eventfd in self.event_fds.drain(..).filter_map(|(_, x)| Weak::upgrade(&x)) {
            let _ = rustix::io::write(&eventfd, &1u64.to_ne_bytes());
        }
    }
}

impl Drop for DrmTimelineDeviceSpecific {
    fn drop(&mut self) {
        // update_device replaces this context after rearming its eventfds on the new device.
        // Unlike explicit invalidation, ordinary destruction must not signal those eventfds.
        self.destroy_syncobjs();
    }
}

/// DRM timeline syncobj
#[derive(Clone, Debug)]
pub struct DrmTimeline(pub(super) Arc<DrmTimelineInner>);

impl PartialEq for DrmTimeline {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl DrmTimeline {
    /// Import DRM timeline from file descriptor
    pub fn new(device: &DrmDeviceFd, fd: OwnedFd) -> io::Result<Self> {
        let dev_ctx = Mutex::new(DrmTimelineDeviceSpecific::import(fd.as_fd(), device)?);
        Ok(Self(Arc::new(DrmTimelineInner {
            timeline_fd: fd,
            dev_ctx,
        })))
    }

    /// Query the last signalled timeline point
    pub fn query_signalled_point(&self) -> io::Result<u64> {
        let ctx = self.0.dev_ctx.lock().unwrap();
        let device = ctx
            .device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?;

        let mut points = [0];
        device.syncobj_timeline_query(&[ctx.syncobj], &mut points, false)?;
        Ok(points[0])
    }
}

/// Point on a DRM timeline syncobj
#[derive(Clone, Debug)]
pub struct DrmSyncPoint {
    pub(super) timeline: DrmTimeline,
    pub(super) point: u64,
}

impl DrmSyncPoint {
    /// Borrow the [`DrmTimeline`] this point lives on.
    pub fn timeline(&self) -> &DrmTimeline {
        &self.timeline
    }

    /// Numeric timeline value for this point.
    pub fn point(&self) -> u64 {
        self.point
    }

    /// Create an eventfd that will be signaled by the syncpoint
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "android"))]
    pub fn eventfd(&self) -> io::Result<Arc<OwnedFd>> {
        let fd = rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
        )?;
        let mut ctx = self.timeline.0.dev_ctx.lock().unwrap();
        ctx.device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?
            .syncobj_eventfd(ctx.syncobj, self.point, fd.as_fd(), false)?;

        let fd = Arc::new(fd);
        ctx.event_fds.retain(|(_, fd)| fd.upgrade().is_some());
        ctx.event_fds.push((self.point, Arc::downgrade(&fd)));
        Ok(fd)
    }

    /// Create an eventfd that will be signaled by the syncpoint
    #[cfg(not(any(target_os = "linux", target_os = "freebsd", target_os = "android")))]
    pub fn eventfd(&self) -> io::Result<Arc<OwnedFd>> {
        Err(io::Error::from(io::ErrorKind::Unsupported))
    }

    /// Signal the sync point.
    pub fn signal(&self) -> io::Result<()> {
        let ctx = self.timeline.0.dev_ctx.lock().unwrap();
        ctx.device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?
            .syncobj_timeline_signal(&[ctx.syncobj], &[self.point])
    }

    /// Wait for sync point.
    pub fn wait(&self, timeout_nsec: i64) -> io::Result<()> {
        let ctx = self.timeline.0.dev_ctx.lock().unwrap();
        ctx.device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?
            .syncobj_timeline_wait(&[ctx.syncobj], &[self.point], timeout_nsec, false, false, false)?;
        Ok(())
    }

    /// Export DRM sync file for sync point.
    pub fn export_sync_file(&self) -> io::Result<OwnedFd> {
        let mut ctx = self.timeline.0.dev_ctx.lock().unwrap();
        ctx.with_scratch(|device, timeline, scratch| {
            device.syncobj_timeline_transfer(timeline, scratch, self.point, 0)?;
            device.syncobj_to_fd(scratch, true)
        })
    }

    /// Import a DRM sync file fd as the materialized fence at this
    /// timeline point. Symmetric counterpart of
    /// [`DrmSyncPoint::export_sync_file`].
    ///
    /// Internally reuses a binary syncobj container, imports the sync
    /// file fence into it via the `IMPORT_SYNC_FILE` ioctl (raw
    /// because the `drm` crate's public wrapper hardcodes the
    /// destination handle to `0`, which the kernel rejects with
    /// `ENOENT` — only the two-step `drmSyncobjCreate` +
    /// `drmSyncobjImportSyncFile(existing_handle, fd)` pattern is
    /// supported, mirroring libdrm). Then transfers the container's
    /// point 0 into this timeline at `self.point`. Importing replaces
    /// the previous payload; already transferred fences keep their
    /// own references. Failed operations discard the container.
    ///
    /// Mirrors `wlr_drm_syncobj_timeline_import_sync_file`. Used by
    /// compositors that drive Vulkan explicit sync via
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT` and need to
    /// inject the resulting sync-file fence into the client's
    /// release point.
    pub fn import_sync_file(&self, fd: BorrowedFd<'_>) -> io::Result<()> {
        use rustix::ioctl::{Updater, ioctl, opcode::read_write};
        use std::os::fd::AsRawFd;

        const DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE: rustix::ioctl::Opcode =
            read_write::<drm_ffi::drm_syncobj_handle>(drm_ffi::DRM_IOCTL_BASE, 0xC2);

        let mut ctx = self.timeline.0.dev_ctx.lock().unwrap();
        ctx.with_scratch(|device, timeline, scratch| {
            let mut args = drm_ffi::drm_syncobj_handle {
                handle: scratch.into(),
                flags: drm_ffi::DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE,
                fd: fd.as_raw_fd(),
                pad: 0,
                point: 0,
            };
            // SAFETY: `device.as_fd()` is a valid DRM device fd;
            // `drm_ffi::drm_syncobj_handle` is the type expected by the
            // DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE ioctl.
            unsafe {
                ioctl(
                    device.as_fd(),
                    Updater::<DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, _>::new(&mut args),
                )
            }?;

            device.syncobj_timeline_transfer(scratch, timeline, 0, self.point)
        })
    }

    /// Create an [`calloop::EventSource`] and [`Blocker`] for this sync point.
    ///
    /// This will fail if `drmSyncobjEventfd` isn't supported by the device. See
    /// [`supports_syncobj_eventfd`](super::supports_syncobj_eventfd).
    pub fn generate_blocker(&self) -> io::Result<(DrmSyncPointBlocker, DrmSyncPointSource)> {
        let fd = self.eventfd()?;
        let signal = Arc::new(AtomicBool::new(false));
        let blocker = DrmSyncPointBlocker {
            signal: signal.clone(),
        };
        let source = DrmSyncPointSource {
            source: Generic::new(fd, Interest::READ, Mode::Level),
            signal,
        };
        Ok((blocker, source))
    }
}

impl Fence for DrmSyncPoint {
    fn is_signaled(&self) -> bool {
        self.timeline
            .query_signalled_point()
            .ok()
            .is_some_and(|point| point >= self.point)
    }

    fn wait(&self) -> Result<(), Interrupted> {
        self.wait(i64::MAX).map_err(|_| Interrupted)
    }

    fn is_exportable(&self) -> bool {
        true
    }

    fn export(&self) -> Option<OwnedFd> {
        self.export_sync_file().ok()
    }
}

/// Event source generating an event when a [`DrmSyncPoint`] is signalled..
#[derive(Debug)]
pub struct DrmSyncPointSource {
    source: Generic<Arc<OwnedFd>>,
    signal: Arc<AtomicBool>,
}

impl EventSource for DrmSyncPointSource {
    type Event = ();
    type Metadata = ();
    type Ret = Result<(), std::io::Error>;
    type Error = io::Error;

    fn process_events<C>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: C,
    ) -> Result<PostAction, Self::Error>
    where
        C: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        self.signal.store(true, Ordering::SeqCst);
        self.source
            .process_events(readiness, token, |_, _| Ok(PostAction::Remove))?;
        callback((), &mut ())?;
        Ok(PostAction::Remove)
    }

    fn register(&mut self, poll: &mut Poll, token_factory: &mut TokenFactory) -> calloop::Result<()> {
        self.source.register(poll, token_factory)?;
        Ok(())
    }

    fn reregister(&mut self, poll: &mut Poll, token_factory: &mut TokenFactory) -> calloop::Result<()> {
        self.source.reregister(poll, token_factory)?;
        Ok(())
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.source.unregister(poll)?;
        Ok(())
    }
}

/// [`Blocker`] implementation for an accompaning [`DrmSyncPointSource`]
#[derive(Debug)]
pub struct DrmSyncPointBlocker {
    signal: Arc<AtomicBool>,
}

impl Blocker for DrmSyncPointBlocker {
    fn state(&self) -> BlockerState {
        if self.signal.load(Ordering::SeqCst) {
            BlockerState::Released
        } else {
            BlockerState::Pending
        }
    }
}
