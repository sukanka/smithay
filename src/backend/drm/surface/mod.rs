use std::io;
use std::ops::RangeInclusive;
use std::os::unix::io::{AsFd, BorrowedFd};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use drm::Device as BasicDevice;
use drm::control::{Device as ControlDevice, Mode, PageFlipFlags, connector, crtc, framebuffer, plane};

use libc::dev_t;

pub(super) mod atomic;
#[cfg(feature = "backend_gbm")]
pub(super) mod gbm;
pub(super) mod legacy;
use super::{
    DrmDeviceFd, PlaneClaim, PlaneInfo, PlaneType, Planes,
    color::{Colorspace, ConnectorColorState},
    colorop::{ColorPipeline, ResolvedColorPipeline},
    device::PlaneClaimStorage,
    error::Error,
    plane_type,
};
use crate::utils::DevPath;
use crate::utils::{Buffer, Physical, Point, Rectangle, Transform};
use atomic::AtomicDrmSurface;
use legacy::LegacyDrmSurface;

/// An open crtc + plane combination that can be used for scan-out
#[derive(Debug)]
pub struct DrmSurface {
    // This field is only read when 'backend_session' is enabled
    #[allow(dead_code)]
    pub(super) dev_id: dev_t,
    pub(super) crtc: crtc::Handle,
    pub(super) planes: Planes,
    pub(super) internal: Arc<DrmSurfaceInternal>,
    pub(super) plane_claim_storage: PlaneClaimStorage,
    pub(super) primary_plane: (PlaneInfo, PlaneClaim),
}

#[derive(Debug)]
struct PlaneDamageInner {
    drm: DrmDeviceFd,
    blob: Option<drm::control::property::Value<'static>>,
}

impl Drop for PlaneDamageInner {
    fn drop(&mut self) {
        // There is nothing we can do if that fails
        if let Some(drm::control::property::Value::Blob(id)) = self.blob.take() {
            let _ = self.drm.destroy_property_blob(id);
        }
    }
}

#[derive(Debug)]
/// Helper for `FB_DAMAGE_CLIPS`
pub struct PlaneDamageClips {
    inner: Arc<PlaneDamageInner>,
}

impl PlaneDamageClips {
    /// Returns the underlying blob
    pub fn blob(&self) -> drm::control::property::Value<'_> {
        self.inner.blob.unwrap()
    }
}

impl PlaneDamageClips {
    /// Initialize damage clips for a a plane
    #[profiling::function]
    pub fn from_damage(
        device: &DrmDeviceFd,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        dst_transform: Transform,
        damage_transform: Transform,
        damage: impl IntoIterator<Item = Rectangle<i32, Physical>>,
    ) -> io::Result<Option<Self>> {
        let mut rects = damage_clip_rects(src, dst, dst_transform, damage_transform, damage);
        if rects.is_empty() {
            return Ok(None);
        }
        Self::from_rects(device, &mut rects).map(Some)
    }

    pub(super) fn from_rects(device: &DrmDeviceFd, rects: &mut [[i32; 4]]) -> io::Result<Self> {
        // drm_mode_rect consists of these four i32 endpoints, in this order. Arrays have no
        // padding, and the ioctl only reads their bytes when creating the property blob.
        const _: () =
            assert!(std::mem::size_of::<[i32; 4]>() == std::mem::size_of::<drm_ffi::drm_mode_rect>());
        let data = unsafe {
            std::slice::from_raw_parts_mut(rects.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(rects))
        };

        let blob = drm_ffi::mode::create_property_blob(device.as_fd(), data)?;

        Ok(PlaneDamageClips {
            inner: Arc::new(PlaneDamageInner {
                drm: device.clone(),
                blob: Some(drm::control::property::Value::Blob(blob.blob_id as u64)),
            }),
        })
    }
}

/// The exact buffer-space rectangles passed to FB_DAMAGE_CLIPS, including rounding.
pub(super) fn damage_clip_rects(
    src: Rectangle<f64, Buffer>,
    dst: Rectangle<i32, Physical>,
    dst_transform: Transform,
    damage_transform: Transform,
    damage: impl IntoIterator<Item = Rectangle<i32, Physical>>,
) -> Vec<[i32; 4]> {
    let scale = src.size / dst.size.to_logical(1).to_buffer(1, dst_transform).to_f64();
    damage
        .into_iter()
        .map(|rect| {
            let mut rect = rect
                .to_f64()
                .to_logical(1f64)
                .to_buffer(
                    1f64,
                    damage_transform,
                    &src.size.to_logical(scale, damage_transform),
                )
                .upscale(scale);
            rect.loc += src.loc;
            let rect = rect.to_i32_up::<i32>();
            [
                rect.loc.x,
                rect.loc.y,
                rect.loc.x.saturating_add(rect.size.w),
                rect.loc.y.saturating_add(rect.size.h),
            ]
        })
        .collect()
}

/// A small per-plane cache. Bounding both entries and rectangles avoids retaining arbitrary
/// client damage indefinitely. The value owns its blob independently of any in-flight frame.
#[cfg(all(feature = "wayland_frontend", feature = "backend_gbm"))]
#[derive(Debug)]
pub(super) struct DamageClipsCache<T> {
    entries: Vec<(Vec<[i32; 4]>, T)>,
}

#[cfg(all(feature = "wayland_frontend", feature = "backend_gbm"))]
impl<T> Default for DamageClipsCache<T> {
    fn default() -> Self {
        Self { entries: Vec::new() }
    }
}

#[cfg(all(feature = "wayland_frontend", feature = "backend_gbm"))]
impl<T: Clone> DamageClipsCache<T> {
    pub(super) fn get_or_create(
        &mut self,
        mut rects: Vec<[i32; 4]>,
        create: impl FnOnce(&mut [[i32; 4]]) -> io::Result<T>,
    ) -> io::Result<Option<T>> {
        if rects.is_empty() {
            return Ok(None);
        }
        if let Some(index) = self.entries.iter().position(|(cached, _)| *cached == rects) {
            let entry = self.entries.remove(index);
            let value = entry.1.clone();
            self.entries.push(entry);
            return Ok(Some(value));
        }

        let value = create(&mut rects)?;
        if rects.len() <= 64 {
            if self.entries.len() == 4 {
                self.entries.remove(0);
            }
            self.entries.push((rects, value.clone()));
        }
        Ok(Some(value))
    }
}

impl Clone for PlaneDamageClips {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

/// State of a single plane
#[derive(Debug, Clone)]
pub struct PlaneState<'a> {
    /// Handle of the plane
    pub handle: plane::Handle,
    /// Configuration for that plane
    ///
    /// Can be `None` if nothing is attached
    pub config: Option<PlaneConfig<'a>>,
}

/// Configuration for a single plane
#[derive(Debug, Clone)]
pub struct PlaneConfig<'a> {
    /// Source [`Rectangle`] of the attached framebuffer
    pub src: Rectangle<f64, Buffer>,
    /// Destination [`Rectangle`] on the CRTC
    pub dst: Rectangle<i32, Physical>,
    /// Transform for the attached framebuffer
    pub transform: Transform,
    /// Alpha value for the plane
    pub alpha: f32,
    /// Damage clips of the attached framebuffer
    pub damage_clips: Option<drm::control::property::Value<'a>>,
    /// Framebuffer handle
    pub fb: framebuffer::Handle,
    /// Optional fence
    pub fence: Option<BorrowedFd<'a>>,
    /// Color pipeline to process the plane's pixels with during scanout.
    ///
    /// `None` sets the plane's `COLOR_PIPELINE` property to `Bypass` (when the plane has
    /// one); `Some` selects the resolved pipeline and programs its colorops in the same
    /// commit. See [`ScanoutColorTransform::resolve`](super::colorop::ScanoutColorTransform::resolve).
    pub color_pipeline: Option<&'a ResolvedColorPipeline>,
}

/// VRR support state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VrrSupport {
    /// VRR is generally not supported
    NotSupported,
    /// VRR is supported, but changing it requires a modeset
    RequiresModeset,
    /// VRR is supported and can be changed without a modeset
    Supported,
}

#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum DrmSurfaceInternal {
    Atomic(AtomicDrmSurface),
    Legacy(LegacyDrmSurface),
}

impl AsFd for DrmSurface {
    fn as_fd(&self) -> BorrowedFd<'_> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.fd.as_fd(),
            DrmSurfaceInternal::Legacy(surf) => surf.fd.as_fd(),
        }
    }
}
impl BasicDevice for DrmSurface {}
impl ControlDevice for DrmSurface {}

impl DrmSurface {
    /// Returns the underlying [`DrmDeviceFd`]
    pub fn device_fd(&self) -> &DrmDeviceFd {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.device_fd(),
            DrmSurfaceInternal::Legacy(surf) => surf.device_fd(),
        }
    }

    /// Returns whether this surface is using the legacy api
    pub fn is_legacy(&self) -> bool {
        matches!(&*self.internal, DrmSurfaceInternal::Legacy(_))
    }

    /// Returns the underlying [`crtc`](drm::control::crtc) of this surface
    pub fn crtc(&self) -> crtc::Handle {
        self.crtc
    }

    /// Returns the underlying primary [`plane`](drm::control::plane) of this surface
    pub fn plane(&self) -> plane::Handle {
        self.primary_plane.0.handle
    }

    /// Returns the [`PlaneInfo`] of the underlying primary [`plane`](drm::control::plane) of this surface
    pub fn plane_info(&self) -> &PlaneInfo {
        &self.primary_plane.0
    }

    /// Returns the color pipelines advertised on the given plane.
    ///
    /// See [`DrmDevice::plane_color_pipelines`](super::DrmDevice::plane_color_pipelines) for
    /// more details; an empty list means the plane offers no (usable) pipelines.
    pub fn plane_color_pipelines(&self, plane: plane::Handle) -> Result<Vec<ColorPipeline>, Error> {
        if self.is_legacy() {
            return Ok(Vec::new());
        }
        super::colorop::plane_color_pipelines(self, plane)
    }

    /// Currently used [`connector`](drm::control::connector)s of this surface
    pub fn current_connectors(&self) -> impl IntoIterator<Item = connector::Handle> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.current_connectors(),
            DrmSurfaceInternal::Legacy(surf) => surf.current_connectors(),
        }
    }

    /// Returns the pending [`connector`](drm::control::connector)s
    /// used after the next [`commit`](DrmSurface::commit) of this surface
    pub fn pending_connectors(&self) -> impl IntoIterator<Item = connector::Handle> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.pending_connectors(),
            DrmSurfaceInternal::Legacy(surf) => surf.pending_connectors(),
        }
    }

    /// Tries to add a new [`connector`](drm::control::connector)
    /// to be used after the next commit.
    ///
    /// **Warning**: You need to make sure, that the connector is not used with another surface
    /// or was properly removed via `remove_connector` + `commit` before adding it to another surface.
    /// Behavior if failing to do so is undefined, but might result in rendering errors or the connector
    /// getting removed from the other surface without updating it's internal state.
    ///
    /// Fails if the `connector` is not compatible with the underlying [`crtc`](drm::control::crtc)
    /// (e.g. no suitable [`encoder`](drm::control::encoder) may be found)
    /// or is not compatible with the currently pending
    /// [`Mode`](drm::control::Mode).
    pub fn add_connector(&self, connector: connector::Handle) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.add_connector(connector),
            DrmSurfaceInternal::Legacy(surf) => surf.add_connector(connector),
        }
    }

    /// Tries to mark a [`connector`](drm::control::connector)
    /// for removal on the next commit.
    pub fn remove_connector(&self, connector: connector::Handle) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.remove_connector(connector),
            DrmSurfaceInternal::Legacy(surf) => surf.remove_connector(connector),
        }
    }

    /// Tries to replace the current connector set with the newly provided one on the next commit.
    ///
    /// Fails if one new `connector` is not compatible with the underlying [`crtc`](drm::control::crtc)
    /// (e.g. no suitable [`encoder`](drm::control::encoder) may be found)
    /// or is not compatible with the currently pending
    /// [`Mode`](drm::control::Mode).
    pub fn set_connectors(&self, connectors: &[connector::Handle]) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.set_connectors(connectors),
            DrmSurfaceInternal::Legacy(surf) => surf.set_connectors(connectors),
        }
    }

    /// Returns the currently active [`Mode`](drm::control::Mode)
    /// of the underlying [`crtc`](drm::control::crtc)
    pub fn current_mode(&self) -> Mode {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.current_mode(),
            DrmSurfaceInternal::Legacy(surf) => surf.current_mode(),
        }
    }

    /// Returns the currently pending [`Mode`](drm::control::Mode)
    /// to be used after the next commit.
    pub fn pending_mode(&self) -> Mode {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.pending_mode(),
            DrmSurfaceInternal::Legacy(surf) => surf.pending_mode(),
        }
    }

    /// Tries to set a new [`Mode`](drm::control::Mode)
    /// to be used after the next commit.
    ///
    /// Fails if the mode is not compatible with the underlying
    /// [`crtc`](drm::control::crtc) or any of the
    /// pending [`connector`](drm::control::connector)s.
    pub fn use_mode(&self, mode: Mode) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.use_mode(mode),
            DrmSurfaceInternal::Legacy(surf) => surf.use_mode(mode),
        }
    }

    /// Returns if Variable Refresh Rate is advertised as supported by the given connector.
    ///
    /// Note: This will always return [`VrrSupport::NotSupported`] if the underlying
    /// implementation is using the legacy DRM api.
    pub fn vrr_supported(&self, conn: connector::Handle) -> Result<VrrSupport, Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.vrr_supported(conn),
            DrmSurfaceInternal::Legacy(_) => Ok(VrrSupport::NotSupported),
        }
    }

    /// Returns whether the next frame state would set Variable Refresh Rate as enabled.
    ///
    /// Note: This will always return `false` if the underlying implementation is using the
    /// legacy DRM api.
    pub fn vrr_enabled(&self) -> bool {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.vrr_enabled(),
            DrmSurfaceInternal::Legacy(_) => false,
        }
    }

    /// Tries to set Variable Refresh Rate (VRR) for the next frame.
    ///
    /// Doing so might cause [`DrmSurface::commit_pending`] to return `true`.
    /// Check [`DrmSurface::vrr_supported`], which indicates if VRR can be
    /// used without a modeset on the attached connectors.
    ///
    /// Disabling VRR on legacy DRM is a no-op. Enabling VRR returns [`Error::UnknownProperty`].
    pub fn use_vrr(&self, vrr: bool) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.use_vrr(vrr),
            DrmSurfaceInternal::Legacy(_) => {
                if vrr {
                    Err(Error::UnknownProperty {
                        handle: self.crtc.into(),
                        name: "VRR_ENABLED",
                    })
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Returns the colorspaces supported by the given connector's `Colorspace` property.
    ///
    /// Contains at least [`Colorspace::Default`], which is also the only entry if the
    /// connector has no `Colorspace` property or the underlying implementation is using the
    /// legacy DRM api.
    pub fn supported_colorspaces(&self, conn: connector::Handle) -> Result<Vec<Colorspace>, Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.supported_colorspaces(conn),
            DrmSurfaceInternal::Legacy(_) => Ok(vec![Colorspace::Default]),
        }
    }

    /// Returns whether the given connector supports the `HDR_OUTPUT_METADATA` property.
    ///
    /// Note: This will always return `false` if the underlying implementation is using the
    /// legacy DRM api.
    pub fn hdr_metadata_supported(&self, conn: connector::Handle) -> Result<bool, Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.hdr_metadata_supported(conn),
            DrmSurfaceInternal::Legacy(_) => Ok(false),
        }
    }

    /// Returns whether the connector exposes NVIDIA's `NV_HDMI_VSIF_METADATA` property.
    ///
    /// This tests driver support only; consult the display's EDID before requesting a
    /// vendor-specific format. Always returns `false` on the legacy DRM api.
    pub fn hdmi_vsif_supported(&self, conn: connector::Handle) -> Result<bool, Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.hdmi_vsif_supported(conn),
            DrmSurfaceInternal::Legacy(_) => Ok(false),
        }
    }

    /// Returns the valid range of the given connector's `max bpc` property, or `None` if the
    /// connector has no such property or the underlying implementation is using the legacy
    /// DRM api.
    pub fn max_bpc_range(&self, conn: connector::Handle) -> Result<Option<RangeInclusive<u32>>, Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.max_bpc_range(conn),
            DrmSurfaceInternal::Legacy(_) => Ok(None),
        }
    }

    /// Returns the [`ConnectorColorState`] to be used after the next commit.
    pub fn pending_color_state(&self) -> ConnectorColorState {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.pending_color_state(),
            DrmSurfaceInternal::Legacy(_) => ConnectorColorState::default(),
        }
    }

    /// Returns the currently active [`ConnectorColorState`].
    pub fn current_color_state(&self) -> ConnectorColorState {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.current_color_state(),
            DrmSurfaceInternal::Legacy(_) => ConnectorColorState::default(),
        }
    }

    /// Stages a new [`ConnectorColorState`] (colorspace, HDR metadata, HDMI VSIF, max bpc) to be applied
    /// on the next commit.
    ///
    /// A change to the color state causes [`DrmSurface::commit_pending`] to return `true`; the
    /// state is applied together with the mode, CRTC and plane state in a *single* atomic
    /// commit. It is never applied via page flips: some drivers treat connector color property
    /// changes as requiring a full modeset and misbehave when they are committed with
    /// incomplete pipeline state.
    ///
    /// This convenience method tests with a temporary 8-bit dumb framebuffer. A rejection
    /// may be specific to that buffer's format or modifier; applications with a framebuffer
    /// available should use [`use_color_state_with_planes`](Self::use_color_state_with_planes).
    ///
    /// Use [`supported_colorspaces`](DrmSurface::supported_colorspaces),
    /// [`hdr_metadata_supported`](DrmSurface::hdr_metadata_supported),
    /// [`hdmi_vsif_supported`](DrmSurface::hdmi_vsif_supported) and
    /// [`max_bpc_range`](DrmSurface::max_bpc_range) to probe for driver support, and the
    /// sink's EDID (e.g. via `smithay-drm-extras`) for what the connected display can accept.
    ///
    /// Fails with [`Error::UnknownProperty`] if the state requests a property (or colorspace)
    /// a connector doesn't expose, or on the legacy DRM api for any non-default state.
    pub fn use_color_state(&self, state: ConnectorColorState) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.use_color_state(state),
            DrmSurfaceInternal::Legacy(_) => {
                if state == ConnectorColorState::default() {
                    Ok(())
                } else {
                    Err(Error::UnknownProperty {
                        handle: self.crtc.into(),
                        name: "Colorspace",
                    })
                }
            }
        }
    }

    /// Tests and stages connector color state using the supplied framebuffer and plane state.
    ///
    /// The primary plane must contain a framebuffer. Include all other planes used on this
    /// CRTC, using `config: None` to disable a plane for the test. The framebuffers and any
    /// referenced color-pipeline blobs must remain alive until this method returns.
    ///
    /// This issues only `TEST_ONLY | ALLOW_MODESET`; it does not display or write the buffers.
    /// Pending color state is replaced only after a successful test. The next full commit
    /// still validates the actual submitted frame. Test failures preserve their DRM errno.
    /// On the legacy DRM api, only the default color state is accepted.
    pub fn use_color_state_with_planes(
        &self,
        state: ConnectorColorState,
        planes: &[PlaneState<'_>],
    ) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.use_color_state_with_planes(state, planes),
            DrmSurfaceInternal::Legacy(_) => self.use_color_state(state),
        }
    }

    /// Disables the given plane.
    ///
    /// Errors if the plane is not supported by this crtc or if the underlying
    /// implementation does not support the use of planes.
    pub fn clear_plane(&self, plane: plane::Handle) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.clear_plane(plane),
            DrmSurfaceInternal::Legacy(_) => Err(Error::NonPrimaryPlane(plane)),
        }
    }

    /// Returns true whenever any state changes are pending to be committed
    ///
    /// The following functions may trigger a pending commit:
    /// - [`add_connector`](DrmSurface::add_connector)
    /// - [`remove_connector`](DrmSurface::remove_connector)
    /// - [`use_mode`](DrmSurface::use_mode)
    pub fn commit_pending(&self) -> bool {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.commit_pending(),
            DrmSurfaceInternal::Legacy(surf) => surf.commit_pending(),
        }
    }

    /// Test a state given a set of framebuffers.
    ///
    /// *Note*: This will always return `Ok` for legacy devices if `allow_modeset = false`.
    /// The legacy drm api has no way to test a buffer without triggering a modeset.
    #[profiling::function]
    pub fn test_state<'a>(
        &self,
        planes: impl IntoIterator<Item = PlaneState<'a>>,
        allow_modeset: bool,
        async_commit: bool,
    ) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.test_state(planes, allow_modeset, async_commit),
            DrmSurfaceInternal::Legacy(surf) => {
                let fb = ensure_legacy_planes(self, planes)?;

                if allow_modeset {
                    surf.test_buffer(fb, &self.pending_mode())
                } else {
                    // Legacy can not test a buffer without triggering a modeset, so we can
                    // only assume it works and hope for the best. A later call to commit or
                    // page_flip will show the correct result
                    Ok(())
                }
            }
        }
    }

    /// Commit the pending state rendering a given set of framebuffers.
    ///
    /// *Note*: This will trigger a full modeset on the underlying device,
    /// potentially causing some flickering. Check before performing this
    /// operation if a commit really is necessary using [`commit_pending`](DrmSurface::commit_pending).
    ///
    /// This operation is not necessarily blocking until the crtc is in the desired state,
    /// but will trigger a `vblank` event once done.
    /// Make sure to have the device registered in your event loop prior to invoking this, to not miss
    /// any generated event.
    #[profiling::function]
    pub fn commit<'a>(
        &self,
        planes: impl IntoIterator<Item = PlaneState<'a>>,
        flip_flags: PageFlipFlags,
    ) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.commit(planes, flip_flags),
            DrmSurfaceInternal::Legacy(surf) => {
                let fb = ensure_legacy_planes(self, planes)?;
                surf.commit(fb, flip_flags)
            }
        }
    }

    /// Page-flip the underlying [`crtc`](drm::control::crtc)
    /// to a new given set of [`framebuffer`]s.
    ///
    /// This will not cause the crtc to modeset.
    ///
    /// This operation is not blocking and will produce a `vblank` event once swapping is done.
    /// Make sure to have the device registered in your event loop to not miss the event.
    #[profiling::function]
    pub fn page_flip<'a>(
        &self,
        planes: impl IntoIterator<Item = PlaneState<'a>>,
        flip_flags: PageFlipFlags,
    ) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.page_flip(planes, flip_flags),
            DrmSurfaceInternal::Legacy(surf) => {
                let fb = ensure_legacy_planes(self, planes)?;
                surf.page_flip(fb, flip_flags)
            }
        }
    }

    /// Returns a set of available planes for this surface
    pub fn planes(&self) -> &Planes {
        &self.planes
    }

    /// Claim a plane so that it won't be used by a different crtc
    ///  
    /// Returns `None` if the plane could not be claimed
    pub fn claim_plane(&self, plane: plane::Handle) -> Option<PlaneClaim> {
        // Validate that we are called with an plane that belongs to us
        if self.planes.primary.iter().any(|p| p.handle == plane)
            || self.planes.cursor.iter().any(|p| p.handle == plane)
            || self.planes.overlay.iter().any(|p| p.handle == plane)
        {
            self.plane_claim_storage.claim(plane, self.crtc)
        } else {
            None
        }
    }

    /// Re-evaluates the current state of the crtc.
    ///
    /// It is recommended to call this function after this used [`Session`](crate::backend::session::Session)
    /// gets re-activated / VT switched to.
    ///
    /// Usually you do not need to call this in other circumstances, but if
    /// the state of the crtc is modified elsewhere, you may call this function
    /// to reset it's internal state.
    pub fn reset_state(&self) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.reset_state::<Self>(None),
            DrmSurfaceInternal::Legacy(surf) => surf.reset_state::<Self>(None),
        }
    }

    /// Returns if the underlying device is currently paused or not.
    pub fn is_active(&self) -> bool {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.active.load(Ordering::SeqCst),
            DrmSurfaceInternal::Legacy(surf) => surf.active.load(Ordering::SeqCst),
        }
    }

    #[cfg(feature = "backend_gbm")]
    pub(super) fn span(&self) -> &tracing::Span {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => &surf.span,
            DrmSurfaceInternal::Legacy(surf) => &surf.span,
        }
    }

    /// Clear the surface, setting DPMS state to off and disabling all planes.
    ///
    /// The surface will be re-enabled on the next [`page_flip`][Self::page_flip] or
    /// [`commit`][Self::commit].
    pub fn clear(&self) -> Result<(), Error> {
        match &*self.internal {
            DrmSurfaceInternal::Atomic(surf) => surf.clear(),
            DrmSurfaceInternal::Legacy(surf) => surf.clear(),
        }
    }
}

fn ensure_legacy_planes<'a>(
    dev: &(impl ControlDevice + DevPath),
    planes: impl IntoIterator<Item = PlaneState<'a>>,
) -> Result<framebuffer::Handle, Error> {
    let state = planes.into_iter().next().ok_or(Error::NoPlane)?;

    if plane_type(dev, state.handle)? != PlaneType::Primary {
        return Err(Error::NonPrimaryPlane(state.handle));
    }

    let Some(config) = state.config else {
        // we need a config on the primary plane
        return Err(Error::NoFramebuffer(state.handle));
    };

    if config.dst.loc != Point::default() {
        // legacy does not support crtc position (technically we could do it,
        // but the position can only be changed by commit, not by page-flip,
        // so we just not allow it)
        return Err(Error::UnsupportedPlaneConfiguration(state.handle));
    }

    if config.src.loc != Point::default()
        || config
            .src
            .size
            .to_logical(1.0, Transform::Normal)
            .to_physical(1.0)
            != config.dst.size.to_f64()
    {
        // legacy does not support crop nor scale
        return Err(Error::UnsupportedPlaneConfiguration(state.handle));
    }

    if config.transform != Transform::Normal {
        // legacy does not support transform
        return Err(Error::UnsupportedPlaneConfiguration(state.handle));
    }

    Ok(config.fb)
}
