//! Composition for [`Element`]s using drm planes
//!
//! When possible composition can be (partially) offloaded to the display driver by assigning
//! elements to drm planes. This is especially important for latency intensive fullscreen clients
//! like video renderers or games.
//!
//! The [`DrmCompositor`] does so by walking the stack of provided [`Element`]s from front to back
//! while trying to assign each element to a drm overlay plane. Each item that fails the plane test
//! will be rendered on the primary plane using the provided [`Renderer`].
//! Additionally it will try to assign the top most element that fit's into the cursor size (as specified
//! by the [`DrmDevice`](crate::backend::drm::DrmDevice)) on the cursor plane. If the element can not be
//! directly scanned out, pixman will be used to render the element.
//!
//! Note: While the [`DrmCompositor`] also works on *legacy* drm the use of overlay and cursor planes is disabled in that case.
//! Direct scan-out will only work with an atomic [`DrmSurface`].
//!
//! ## What makes a [`Element`] eligible for direct scan-out
//!
//! ### General
//!
//! First the element has to provide a [`UnderlyingStorage`] which can be exported as a drm framebuffer.
//! Currently this is limited to wayland buffers, but may be extended in the future.
//! This module provides a default exporter based on [`gbm`] which should fit most use-cases.
//!
//! If a certain combination of elements works can only be determined by asking the driver by submitting
//! a atomic commit test. If that test fails the element is scheduled to be rendered on the primary plane.
//!
//! ### Overlay planes
//!
//! The element can only be directly scanned out if it's geometry does not overlap with an already assigned
//! element on a plane higher in the stack.
//!
//! ### Underlay planes
//!
//! An underlay plane is only used if it does not overlap with an already assigned plane lower in the stack
//! and the element is fully opaque.
//!
//! ### Primary plane
//!
//! For an element to be considered to be directly scanned out on the primary plane it has to be the last remaining
//! visible element on the output and no other element has been assigned to the primary plane. If there are multiple
//! element assigned to the primary plane the renderer will be used to composite the primary plane into a allocator
//! provided buffer. Additionally the element has to be either fully opaque or the clear color has to match the CRTC
//! background color and no overlap with an underlay is found.
//!
//! # How to use it
//!
//! ```no_run
//! # use smithay::backend::{
//! #     allocator::gbm::{GbmAllocator, GbmDevice},
//! #     drm::{DrmDevice, DrmDeviceFd},
//! #     renderer::{
//! #       element::surface::WaylandSurfaceRenderElement,
//! #       gles::{GlesTexture, GlesRenderer},
//! #     },
//! # };
//! # use drm_fourcc::{DrmFormat, DrmFourcc, DrmModifier};
//! # use std::{collections::HashSet, mem::MaybeUninit};
//! #
//! use smithay::{
//!     backend::drm::{
//!         compositor::{DrmCompositor, FrameFlags},
//!         exporter::gbm::GbmFramebufferExporter,
//!         DrmSurface,
//!     },
//!     backend::renderer::PresentationMode,
//!     output::{Output, PhysicalProperties, Subpixel},
//!     utils::Size,
//! };
//!
//! // ...initialize the output, drm device, drm surface and allocator
//! #
//! # const CLEAR_COLOR: [f32; 4] = [0f32, 0f32, 0f32, 0f32];
//! #
//! let output = Output::new(
//!     "e-DP".into(),
//!     PhysicalProperties {
//!         size: Size::from((800, 600)),
//!         make: "N/A".into(),
//!         model: "N/A".into(),
//!         subpixel: Subpixel::Unknown,
//!         serial_number: "N/A".into(),
//!     },
//! );
//!
//! # let device: DrmDevice = todo!();
//! # let surface: DrmSurface = todo!();
//! # let allocator: GbmAllocator<DrmDeviceFd> = todo!();
//! # let exporter: GbmFramebufferExporter<DrmDeviceFd> = todo!();
//! # let color_formats = [DrmFourcc::Argb8888];
//! # let renderer_formats = HashSet::from([DrmFormat {
//! #     code: DrmFourcc::Argb8888,
//! #     modifier: DrmModifier::Linear,
//! # }]);
//! # let gbm: GbmDevice<DrmDeviceFd> = todo!();
//! # let mut renderer: GlesRenderer = todo!();
//! #
//! let mut compositor: DrmCompositor<_, _, (), _> = DrmCompositor::new(
//!     &output,
//!     surface,
//!     None,
//!     allocator,
//!     exporter,
//!     color_formats,
//!     renderer_formats,
//!     device.cursor_size(),
//!     Some(gbm),
//! )
//! .expect("failed to initialize drm compositor");
//!
//! # let elements: Vec<WaylandSurfaceRenderElement<GlesRenderer>> = Vec::new();
//! let render_frame_result = compositor
//!     .render_frame::<_, _>(&mut renderer, &elements, CLEAR_COLOR, FrameFlags::DEFAULT, PresentationMode::VSync)
//!     .expect("failed to render frame");
//!
//! if !render_frame_result.is_empty {
//!     compositor.queue_frame(()).expect("failed to queue frame");
//!
//!     // ...wait for VBlank event
//!
//!     compositor
//!         .frame_submitted()
//!         .expect("failed to mark frame as submitted");
//! } else {
//!     // ...re-schedule frame
//! }
//! ```
use std::{
    cell::RefCell,
    collections::HashMap,
    fmt::Debug,
    io::ErrorKind,
    ops::RangeInclusive,
    os::unix::io::{AsFd, OwnedFd},
    str::FromStr,
    sync::Arc,
};

use drm::{
    Device, DriverCapability,
    control::{Device as _, Mode, PageFlipFlags, PlaneType, connector, crtc, framebuffer, plane, property},
};
use drm_fourcc::{DrmFormat, DrmFourcc, DrmModifier};
use indexmap::{IndexMap, IndexSet};
use smallvec::SmallVec;
use tracing::{debug, error, info, info_span, instrument, trace, warn};
use wayland_server::{Resource, protocol::wl_buffer::WlBuffer};

#[cfg(feature = "renderer_pixman")]
use crate::backend::renderer::{
    Frame as _, ImportAll,
    pixman::{PixmanError, PixmanRenderer, PixmanTexture},
};
use crate::{
    backend::{
        SwapBuffersError,
        allocator::{
            Allocator, Buffer, Slot, Swapchain,
            dmabuf::{AsDmabuf, Dmabuf},
            format::{get_bpp, get_opaque, has_alpha},
            gbm::{GbmAllocator, GbmBuffer, GbmBufferFlags, GbmDevice},
        },
        drm::{DrmError, PlaneDamageClips, plane_has_property},
        renderer::{
            Bind, Color32F, DebugFlags, PresentationMode, Renderer, RendererSuper, Texture,
            buffer_y_inverted,
            damage::{Error as OutputDamageTrackerError, OutputDamageTracker, RenderOutputResult},
            element::{
                Element, Id, Kind, RenderElement, RenderElementPresentationState, RenderElementState,
                RenderElementStates, RenderingReason, UnderlyingStorage, WeakId,
            },
            sync::SyncPoint,
            utils::{CommitCounter, DamageBag},
        },
    },
    output::OutputModeSource,
    utils::{Buffer as BufferCoords, DevPath, Physical, Point, Rectangle, Scale, Size, Transform},
    wayland::{dmabuf::get_dmabuf, shm, single_pixel_buffer},
};

use super::{
    DrmSurface, Framebuffer, PlaneClaim, PlaneInfo, Planes,
    color::{Colorspace, ConnectorColorState},
    colorop::{
        ColorPipeline, GammaPipelineCache, OwnedBlob, PostBlendEncode, ResolvedColorPipeline,
        ScanoutColorTransform,
    },
    error::AccessError,
    exporter::{ExportBuffer, ExportFramebuffer, gbm::GbmFramebufferExporter, gbm::NodeFilter},
    surface::VrrSupport,
    surface::{DamageClipsCache, damage_clip_rects},
};

mod elements;
mod frame_result;
#[cfg(test)]
mod tests;

use elements::*;
pub use frame_result::*;

impl RenderElementState {
    pub(crate) fn zero_copy(visible_area: usize) -> Self {
        RenderElementState {
            visible_area,
            presentation_state: RenderElementPresentationState::ZeroCopy,
            needs_capture: false,
        }
    }

    pub(crate) fn zero_copy_async(visible_area: usize) -> Self {
        RenderElementState {
            visible_area,
            presentation_state: RenderElementPresentationState::Async,
            needs_capture: false,
        }
    }

    pub(crate) fn rendering_with_reason(reason: RenderingReason) -> Self {
        RenderElementState {
            visible_area: 0,
            presentation_state: RenderElementPresentationState::Rendering { reason: Some(reason) },
            needs_capture: false,
        }
    }
}

#[allow(dead_code)] // This structs purpose is to keep buffer objects alive, most variants won't be read
#[derive(Debug)]
enum ScanoutBuffer<B: Buffer> {
    Wayland(crate::backend::renderer::utils::Buffer),
    Swapchain(Arc<Slot<B>>),
    Cursor(Arc<GbmBuffer>),
}

impl<B: Buffer> Clone for ScanoutBuffer<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Wayland(arg0) => Self::Wayland(arg0.clone()),
            Self::Swapchain(arg0) => Self::Swapchain(arg0.clone()),
            Self::Cursor(arg0) => Self::Cursor(arg0.clone()),
        }
    }
}

impl<B: Buffer> ScanoutBuffer<B> {
    fn acquire_point(
        &self,
        signaled_fence: Option<&Arc<OwnedFd>>,
    ) -> Option<(SyncPoint, Option<Arc<OwnedFd>>)> {
        if let Self::Wayland(buffer) = self {
            // Assume `DrmSyncobjBlocker` is used, so acquire point has already
            // been signaled. Instead of converting with `SyncPoint::from`.
            if buffer.acquire_point().is_some() {
                return Some((SyncPoint::signaled(), signaled_fence.cloned()));
            }
        }
        None
    }
}

impl<B: Buffer> ScanoutBuffer<B> {
    #[inline]
    fn from_underlying_storage(storage: UnderlyingStorage<'_>) -> Option<Self> {
        match storage {
            UnderlyingStorage::Wayland(buffer) => Some(Self::Wayland(buffer.clone())),
            UnderlyingStorage::Memory { .. } => None,
            UnderlyingStorage::SolidColor(_) => None,
        }
    }
}

enum DrmFramebuffer<F: Framebuffer> {
    Exporter(F),
    Gbm(super::gbm::GbmFramebuffer),
}

impl<F> AsRef<framebuffer::Handle> for DrmFramebuffer<F>
where
    F: Framebuffer,
{
    #[inline]
    fn as_ref(&self) -> &framebuffer::Handle {
        match self {
            DrmFramebuffer::Exporter(e) => e.as_ref(),
            DrmFramebuffer::Gbm(g) => g.as_ref(),
        }
    }
}

impl<F> Framebuffer for DrmFramebuffer<F>
where
    F: Framebuffer,
{
    #[inline]
    fn format(&self) -> drm_fourcc::DrmFormat {
        match self {
            DrmFramebuffer::Exporter(e) => e.format(),
            DrmFramebuffer::Gbm(g) => g.format(),
        }
    }
}

impl<F> std::fmt::Debug for DrmFramebuffer<F>
where
    F: Framebuffer + std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exporter(arg0) => f.debug_tuple("Exporter").field(arg0).finish(),
            Self::Gbm(arg0) => f.debug_tuple("Gbm").field(arg0).finish(),
        }
    }
}

struct DrmScanoutBuffer<B: Buffer, F: Framebuffer> {
    buffer: ScanoutBuffer<B>,
    fb: CachedDrmFramebuffer<F>,
}

impl<B: Buffer, F: Framebuffer> Clone for DrmScanoutBuffer<B, F> {
    fn clone(&self) -> Self {
        DrmScanoutBuffer {
            buffer: self.buffer.clone(),
            fb: self.fb.clone(),
        }
    }
}

impl<B, F> std::fmt::Debug for DrmScanoutBuffer<B, F>
where
    B: Buffer + std::fmt::Debug,
    F: Framebuffer + std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DrmScanoutBuffer")
            .field("buffer", &self.buffer)
            .field("fb", &self.fb)
            .finish()
    }
}

impl<B: Buffer, F: Framebuffer> AsRef<framebuffer::Handle> for DrmScanoutBuffer<B, F> {
    #[inline]
    fn as_ref(&self) -> &drm::control::framebuffer::Handle {
        self.fb.as_ref()
    }
}

impl<B: Buffer, F: Framebuffer> Framebuffer for DrmScanoutBuffer<B, F> {
    #[inline]
    fn format(&self) -> drm_fourcc::DrmFormat {
        self.fb.format()
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
enum ElementFramebufferCacheBuffer {
    Wayland(wayland_server::Weak<WlBuffer>),
}

impl ElementFramebufferCacheBuffer {
    #[inline]
    fn from_underlying_storage(storage: &UnderlyingStorage<'_>) -> Option<Self> {
        match storage {
            UnderlyingStorage::Wayland(buffer) => Some(Self::Wayland(buffer.downgrade())),
            UnderlyingStorage::Memory { .. } => None,
            UnderlyingStorage::SolidColor(_) => None,
        }
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct ElementFramebufferCacheKey {
    allow_opaque_fallback: bool,
    buffer: ElementFramebufferCacheBuffer,
}

impl ElementFramebufferCacheKey {
    #[inline]
    fn from_underlying_storage(storage: &UnderlyingStorage<'_>, allow_opaque_fallback: bool) -> Option<Self> {
        let buffer = ElementFramebufferCacheBuffer::from_underlying_storage(storage)?;
        Some(Self {
            allow_opaque_fallback,
            buffer,
        })
    }
}

impl ElementFramebufferCacheKey {
    #[inline]
    fn is_alive(&self) -> bool {
        match self.buffer {
            ElementFramebufferCacheBuffer::Wayland(ref buffer) => buffer.is_alive(),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct PlanesSnapshot {
    primary: bool,
    cursor_bitmask: u32,
    overlay_bitmask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum PrimaryPlaneFailure {
    /// A failed atomic test or commit. Report it for the requested presentation mode.
    Scanout,
    /// Policy, format, or color rejection, including failures without a specific reason.
    Other(Option<RenderingReason>),
}

impl From<Option<RenderingReason>> for PrimaryPlaneFailure {
    fn from(reason: Option<RenderingReason>) -> Self {
        match reason {
            Some(RenderingReason::ScanoutFailed | RenderingReason::AsyncScanoutFailed) => Self::Scanout,
            reason => Self::Other(reason),
        }
    }
}

impl PrimaryPlaneFailure {
    fn applies_to(self, mode: PresentationMode) -> bool {
        // Format support can differ between synchronous and asynchronous scan-out.
        // Recheck after a mode change instead of advertising a stale feedback tranche.
        match self {
            Self::Other(Some(RenderingReason::FormatUnsupported)) => mode == PresentationMode::VSync,
            Self::Other(Some(RenderingReason::AsyncFormatUnsupported)) => mode == PresentationMode::Async,
            _ => true,
        }
    }

    fn rendering_reason(self, mode: PresentationMode) -> Option<RenderingReason> {
        match self {
            Self::Scanout => Some(match mode {
                PresentationMode::VSync => RenderingReason::ScanoutFailed,
                PresentationMode::Async => RenderingReason::AsyncScanoutFailed,
            }),
            Self::Other(reason) => reason,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct FailedPlanes {
    primary: Option<PrimaryPlaneFailure>,
    // Overlay assignment only caches failures of the actual scanout test.
    overlay_bitmask: u32,
}

#[derive(Debug)]
struct ElementInstanceState {
    properties: PlaneProperties,
    active_planes: PlanesSnapshot,
    failed_planes: FailedPlanes,
}

#[derive(Debug)]
struct ElementState<B: Framebuffer> {
    instances: SmallVec<[ElementInstanceState; 1]>,
    fb_cache: ElementFramebufferCache<B>,
}

impl<B: Framebuffer> ElementState<B> {
    fn forget_failed_planes(current: &mut IndexMap<Id, Self>, previous: &mut IndexMap<Id, Self>) {
        // An interrupted render can leave the last frame in either map.
        for state in current.values_mut().chain(previous.values_mut()) {
            for instance in &mut state.instances {
                instance.failed_planes = Default::default();
            }
        }
    }
}

#[derive(Debug)]
struct ElementFramebufferCache<B>
where
    B: Framebuffer,
{
    /// Cache for framebuffer handles per cache key (e.g. wayland buffer)
    fb_cache: SmallVec<
        [(
            ElementFramebufferCacheKey,
            Result<CachedDrmFramebuffer<B>, ExportBufferError>,
        ); 4],
    >,
}

impl<B> ElementFramebufferCache<B>
where
    B: Framebuffer,
{
    #[inline]
    fn get(
        &self,
        cache_key: &ElementFramebufferCacheKey,
    ) -> Option<Result<&CachedDrmFramebuffer<B>, ExportBufferError>> {
        self.fb_cache.iter().find_map(|(k, r)| {
            if k == cache_key {
                Some(r.as_ref().map_err(|err| *err))
            } else {
                None
            }
        })
    }

    #[inline]
    fn insert(
        &mut self,
        cache_key: ElementFramebufferCacheKey,
        fb: Result<CachedDrmFramebuffer<B>, ExportBufferError>,
    ) {
        self.fb_cache.push((cache_key, fb));
    }

    fn cleanup(&mut self) {
        self.fb_cache.retain(|(key, _)| key.is_alive());
    }
}

impl<B> Default for ElementFramebufferCache<B>
where
    B: Framebuffer,
{
    #[inline]
    fn default() -> Self {
        Self {
            fb_cache: Default::default(),
        }
    }
}

/// Successful imports survive brief composition/occlusion even when their element is not
/// considered for a plane. Keep this separate from frame-specific failed-plane decisions.
/// Keys are weak Wayland identities; the bounded cache belongs to just one DRM compositor.
#[derive(Debug)]
struct RetainedFramebufferCache<B: Framebuffer> {
    entries: Vec<(ElementFramebufferCacheKey, CachedDrmFramebuffer<B>)>,
}

const MAX_RETAINED_FRAMEBUFFERS: usize = 8;

impl<B: Framebuffer> Default for RetainedFramebufferCache<B> {
    fn default() -> Self {
        Self { entries: Vec::new() }
    }
}

impl<B: Framebuffer> RetainedFramebufferCache<B> {
    fn get(&mut self, key: &ElementFramebufferCacheKey) -> Option<CachedDrmFramebuffer<B>> {
        if !key.is_alive() {
            return None;
        }
        let index = self.entries.iter().position(|(cached, _)| cached == key)?;
        let entry = self.entries.remove(index);
        let framebuffer = entry.1.clone();
        self.entries.push(entry);
        Some(framebuffer)
    }

    fn insert(&mut self, key: ElementFramebufferCacheKey, framebuffer: CachedDrmFramebuffer<B>) {
        if !key.is_alive() {
            return;
        }
        if let Some(index) = self.entries.iter().position(|(cached, _)| *cached == key) {
            self.entries.remove(index);
        } else if self.entries.len() == MAX_RETAINED_FRAMEBUFFERS {
            self.entries.remove(0);
        }
        self.entries.push((key, framebuffer));
    }

    fn cleanup(&mut self) {
        self.entries.retain(|(key, _)| key.is_alive());
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
struct PlaneProperties {
    pub src: Rectangle<f64, BufferCoords>,
    pub dst: Rectangle<i32, Physical>,
    pub transform: Transform,
    pub alpha: f32,
    pub format: DrmFormat,
}

impl PlaneProperties {
    #[inline]
    fn is_compatible(&self, other: &PlaneProperties) -> bool {
        self.src == other.src
            && self.dst == other.dst
            && self.transform == other.transform
            && self.alpha == other.alpha
            && self.format == other.format
    }
}

struct ElementPlaneConfig<'a, B: Buffer, F: Framebuffer> {
    z_index: usize,
    geometry: Rectangle<i32, Physical>,
    properties: PlaneProperties,
    buffer: DrmScanoutBuffer<B, F>,
    failed_planes: &'a mut FailedPlanes,
}

#[derive(Debug)]
struct PlaneConfig<B: Buffer, F: Framebuffer> {
    pub properties: PlaneProperties,
    pub buffer: DrmScanoutBuffer<B, F>,
    pub damage_clips: Option<PlaneDamageClips>,
    pub plane_claim: PlaneClaim,
    pub sync: Option<(SyncPoint, Option<Arc<OwnedFd>>)>,
    pub color_pipeline: Option<Arc<ResolvedColorPipeline>>,
}

impl<B: Buffer, F: Framebuffer> PlaneConfig<B, F> {
    #[inline]
    pub fn is_compatible(&self, other: &PlaneConfig<B, F>) -> bool {
        let color_pipeline_compatible = match (&self.color_pipeline, &other.color_pipeline) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        self.properties.is_compatible(&other.properties) && color_pipeline_compatible
    }
}

impl<B: Buffer, F: Framebuffer> Clone for PlaneConfig<B, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            properties: self.properties,
            buffer: self.buffer.clone(),
            damage_clips: self.damage_clips.clone(),
            plane_claim: self.plane_claim.clone(),
            sync: self.sync.clone(),
            color_pipeline: self.color_pipeline.clone(),
        }
    }
}

#[derive(Debug, Clone)]
struct PlaneElementState {
    id: Id,
    commit: CommitCounter,
    z_index: usize,
    cursor_size: Option<Size<i32, Physical>>,
    /// For cursor planes: whether the contents went through the post-blend cursor transform.
    cursor_post_blend: bool,
}

#[derive(Debug)]
struct PlaneState<B: Buffer, F: Framebuffer> {
    skip: bool,
    needs_test: bool,
    element_state: Option<PlaneElementState>,
    config: Option<PlaneConfig<B, F>>,
}

impl<B: Buffer, F: Framebuffer> Default for PlaneState<B, F> {
    #[inline]
    fn default() -> Self {
        Self {
            skip: true,
            needs_test: false,
            element_state: Default::default(),
            config: Default::default(),
        }
    }
}

impl<B: Buffer, F: Framebuffer> PlaneState<B, F> {
    #[inline]
    fn buffer(&self) -> Option<&DrmScanoutBuffer<B, F>> {
        self.config.as_ref().map(|config| &config.buffer)
    }

    #[inline]
    fn is_compatible(&self, other: &Self) -> bool {
        match (self.config.as_ref(), other.config.as_ref()) {
            (Some(a), Some(b)) => a.is_compatible(b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl<B: Buffer, F: Framebuffer> Clone for PlaneState<B, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            skip: self.skip,
            needs_test: self.needs_test,
            element_state: self.element_state.clone(),
            config: self.config.clone(),
        }
    }
}

#[derive(Debug)]
struct FrameState<B: Buffer, F: Framebuffer> {
    planes: SmallVec<[(plane::Handle, PlaneState<B, F>); 10]>,
    async_flip_failed: bool,
    /// Presentation state actually accepted by DRM, not the prepared frame's requested mode.
    presentation_state: Option<FramePresentationState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FramePresentationState {
    mode: PresentationMode,
    vrr: bool,
}

impl<B: Buffer, F: Framebuffer> FrameState<B, F> {
    fn can_skip_plane_test(
        &self,
        is_compatible: bool,
        allow_partial_update: bool,
        presentation_state: FramePresentationState,
    ) -> bool {
        is_compatible && allow_partial_update && self.presentation_state == Some(presentation_state)
    }

    #[inline]
    fn is_assigned(&self, handle: plane::Handle) -> bool {
        self.planes
            .iter()
            .find_map(|(p, state)| {
                if *p == handle {
                    Some(state.config.is_some())
                } else {
                    None
                }
            })
            .unwrap_or(false)
    }

    #[inline]
    fn overlaps(&self, handle: plane::Handle, element_geometry: Rectangle<i32, Physical>) -> bool {
        self.planes
            .iter()
            .find(|(p, _)| *p == handle)
            .and_then(|(_, state)| {
                state
                    .config
                    .as_ref()
                    .map(|config| config.properties.dst.overlaps(element_geometry))
            })
            .unwrap_or(false)
    }

    #[inline]
    fn plane_state(&self, handle: plane::Handle) -> Option<&PlaneState<B, F>> {
        self.planes
            .iter()
            .find_map(|(p, state)| if *p == handle { Some(state) } else { None })
    }

    #[inline]
    fn plane_state_mut(&mut self, handle: plane::Handle) -> Option<&mut PlaneState<B, F>> {
        self.planes
            .iter_mut()
            .find_map(|(p, state)| if *p == handle { Some(state) } else { None })
    }

    fn rendered_primary(&self, primary: plane::Handle) -> Option<&Slot<B>> {
        let state = self.plane_state(primary)?;
        if state.skip {
            return None;
        }
        match &state.buffer()?.buffer {
            ScanoutBuffer::Swapchain(slot) => Some(slot),
            _ => None,
        }
    }

    fn finish_swapchain_flip<A: Allocator<Buffer = B>>(
        &self,
        primary: plane::Handle,
        swapchain: &mut Swapchain<A>,
        result: &Result<PresentationMode, DrmError>,
    ) {
        // The damage tracker and buffer ages advanced when this frame was drawn and
        // queued. An age-one retry with no new damage would reuse the old framebuffer.
        if result.is_err() && self.rendered_primary(primary).is_some() {
            swapchain.reset_buffer_ages();
        }
    }

    #[inline]
    fn plane_properties(&self, handle: plane::Handle) -> Option<&PlaneProperties> {
        self.plane_state(handle)
            .and_then(|state| state.config.as_ref())
            .map(|config| &config.properties)
    }

    #[inline]
    fn plane_buffer(&self, handle: plane::Handle) -> Option<&DrmScanoutBuffer<B, F>> {
        self.plane_state(handle)
            .and_then(|state| state.config.as_ref().map(|config| &config.buffer))
    }
}

impl<B: Buffer, F: Framebuffer> FrameState<B, F> {
    fn from_planes(primary_plane: plane::Handle, planes: &Planes) -> Self {
        let mut tmp = SmallVec::with_capacity(planes.overlay.len() + planes.cursor.len() + 1);
        tmp.push((primary_plane, PlaneState::default()));
        tmp.extend(
            planes
                .cursor
                .iter()
                .map(|info| (info.handle, PlaneState::default())),
        );
        tmp.extend(
            planes
                .overlay
                .iter()
                .map(|info| (info.handle, PlaneState::default())),
        );

        FrameState {
            planes: tmp,
            async_flip_failed: false,
            presentation_state: None,
        }
    }
}

impl<B: Buffer, F: Framebuffer> FrameState<B, F> {
    fn is_fully_compatible(&self, previous_frame: &Self) -> bool {
        self.planes.iter().all(|(handle, state)| {
            previous_frame
                .plane_state(*handle)
                .map(|other| state.is_compatible(other))
                .unwrap_or(false)
        })
    }

    fn mark_configured_planes_for_test(&mut self) {
        for (_, state) in &mut self.planes {
            if state.config.is_some() {
                state.needs_test = true;
            }
        }
    }

    fn mark_element_planes_for_fallback(&mut self) {
        for (_, state) in &mut self.planes {
            if state.element_state.is_some() {
                state.needs_test = true;
            }
        }
    }

    fn needs_complete_test(&self, previous_frame: &Self, allow_partial_update: bool) -> bool {
        !allow_partial_update
            || (self.planes.iter().any(|(_, state)| state.needs_test)
                && !self.is_fully_compatible(previous_frame))
    }

    #[profiling::function]
    #[inline]
    fn set_state(&mut self, plane: plane::Handle, state: PlaneState<B, F>) {
        let current_config = match self.plane_state_mut(plane) {
            Some(config) => config,
            None => return,
        };
        *current_config = state;
    }

    #[profiling::function]
    fn test_state(
        &mut self,
        surface: &DrmSurface,
        supports_fencing: bool,
        plane: plane::Handle,
        state: PlaneState<B, F>,
        allow_modeset: bool,
        presentation_mode: PresentationMode,
    ) -> Result<(), DrmError> {
        let current_config = match self.plane_state_mut(plane) {
            Some(config) => config,
            None => return Ok(()),
        };
        let backup = current_config.clone();
        *current_config = state;

        let res = surface.test_state(
            self.build_planes(surface, supports_fencing, true),
            allow_modeset,
            presentation_mode == PresentationMode::Async,
        );

        if res.is_err() {
            // test failed, restore previous state
            *self.plane_state_mut(plane).unwrap() = backup;
        } else {
            self.planes
                .iter_mut()
                .for_each(|(_, state)| state.needs_test = false);
        }

        res
    }

    #[profiling::function]
    fn test_state_complete(
        &mut self,
        previous_frame: &Self,
        surface: &DrmSurface,
        supports_fencing: bool,
        allow_modeset: bool,
        allow_partial_update: bool,
        presentation_mode: PresentationMode,
    ) -> Result<(), DrmError> {
        if !self.needs_complete_test(previous_frame, allow_partial_update) {
            trace!("skipping fully compatible state test");
            self.planes
                .iter_mut()
                .for_each(|(_, state)| state.needs_test = false);
            return Ok(());
        }

        let res = surface.test_state(
            self.build_planes(surface, supports_fencing, allow_partial_update),
            allow_modeset,
            presentation_mode == PresentationMode::Async,
        );

        if res.is_ok() {
            self.planes
                .iter_mut()
                .for_each(|(_, state)| state.needs_test = false);
        }

        res
    }

    #[profiling::function]
    fn commit(
        &mut self,
        surface: &DrmSurface,
        supports_fencing: bool,
        allow_partial_update: bool,
    ) -> Result<(), crate::backend::drm::error::Error> {
        debug_assert!(!self.planes.iter().any(|(_, state)| state.needs_test));
        surface.commit(
            self.build_planes(surface, supports_fencing, allow_partial_update),
            PageFlipFlags::EVENT,
        )
    }

    #[profiling::function]
    fn page_flip(
        &mut self,
        surface: &DrmSurface,
        supports_fencing: bool,
        allow_partial_update: bool,
        flip_flags: PageFlipFlags,
    ) -> Result<(), crate::backend::drm::error::Error> {
        debug_assert!(!self.planes.iter().any(|(_, state)| state.needs_test));
        surface.page_flip(
            self.build_planes(surface, supports_fencing, allow_partial_update),
            flip_flags,
        )
    }

    #[profiling::function]
    fn build_planes<'a>(
        &'a mut self,
        surface: &'a DrmSurface,
        supports_fencing: bool,
        allow_partial_update: bool,
    ) -> impl IntoIterator<Item = super::PlaneState<'a>> {
        for (_, state) in self.planes.iter_mut().filter(|(_, state)| !state.skip) {
            if let Some(config) = state.config.as_mut() {
                // Try to extract a native fence out of the supplied sync point if any
                // If the sync point has no native fence or the surface does not support
                // fencing force a wait
                if let Some((sync, fence)) = config.sync.as_mut() {
                    if supports_fencing && fence.is_none() {
                        *fence = sync.export().map(Arc::new);
                    }
                }
            }
        }

        self.planes
            .iter_mut()
            .filter(move |(handle, state)| {
                // If we are not allowed to do an partial update we want to update all
                // planes we can claim. This makes sure we also reset planes we never
                // actually used. We can skip getting a claim here if we have a
                // config as this means we already claimed the plane for us.
                if allow_partial_update {
                    // A partial update would technically only have to include planes that
                    // actually changed. This includes planes we previously used and have to
                    // reset and planes we use and want to update.
                    // Both is already encoded into state.skip, so this should be the only
                    // thing we have to consider here.
                    //
                    // But...Unfortunately some drivers seem to have issues with partial
                    // updates, at least when it does not contain the primary plane, resulting
                    // in strange issues like e.g. repeating plane content, side-scrolling planes,
                    // wrapping planes around edges...
                    //
                    // So until these things are fixed just always send the whole state. We do not
                    // have to send planes we never used, but we include planes we want to reset or
                    // that explicitly changed represented by !state.skip and all planes currently in
                    // use represented by having an config defined.
                    !state.skip || state.config.is_some()
                } else {
                    state.config.is_some() || surface.claim_plane(*handle).is_some()
                }
            })
            .map(move |(handle, state)| super::surface::PlaneState {
                handle: *handle,
                config: state.config.as_mut().map(|config| super::PlaneConfig {
                    src: config.properties.src,
                    dst: config.properties.dst,
                    alpha: config.properties.alpha,
                    transform: config.properties.transform,
                    damage_clips: config.damage_clips.as_ref().map(|d| d.blob()),
                    fb: *config.buffer.as_ref(),
                    fence: config
                        .sync
                        .as_ref()
                        .and_then(|(_, fence)| fence.as_ref().map(|fence| fence.as_fd())),
                    color_pipeline: config.color_pipeline.as_deref(),
                }),
            })
    }
}

type CompositorFrameState<A, F> =
    FrameState<<A as Allocator>::Buffer, <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer>;

type FrameErrorType<A, F> = FrameError<
    <A as Allocator>::Error,
    <<A as Allocator>::Buffer as AsDmabuf>::Error,
    <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Error,
>;

pub(crate) type FrameResult<T, A, F> = Result<T, FrameErrorType<A, F>>;

pub(crate) type RenderFrameErrorType<A, F, R> = RenderFrameError<
    <A as Allocator>::Error,
    <<A as Allocator>::Buffer as AsDmabuf>::Error,
    <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Error,
    <R as RendererSuper>::Error,
>;

/// Post-processing applied to cursor plane contents after they are filled.
///
/// Arguments: premultiplied ARGB8888 pixel data, the row stride in bytes, and the buffer's
/// width and height in pixels.
pub type CursorBufferTransformFn = Box<dyn Fn(&mut [u8], u32, (u32, u32)) + Send>;

struct CursorBufferTransform(CursorBufferTransformFn);

/// State of an enabled post-blend encode offload.
#[derive(Debug)]
struct PostBlendState {
    encode: PostBlendEncode,
    /// The per-element transforms retargeted at the normalized linear intermediate.
    transforms: HashMap<Id, ScanoutColorTransform>,
    lut: Arc<OwnedBlob>,
}

impl Debug for CursorBufferTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CursorBufferTransform")
    }
}

#[derive(Debug)]
struct CursorState<G: AsFd + 'static, F: Framebuffer> {
    allocator: GbmAllocator<G>,
    framebuffer_exporter: GbmFramebufferExporter<G>,
    previous_output_transform: Option<Transform>,
    previous_output_scale: Option<Scale<f64>>,
    buffer_cache: CursorBufferCache<F>,
    #[cfg(feature = "renderer_pixman")]
    pixman_renderer: Option<PixmanRenderer>,
}

/// Identifies the source pixels of a cursor plane element.
#[derive(PartialEq)]
enum CursorContentKey {
    /// Contents that stay the same for as long as the element id and commit do, e.g. memory
    /// buffers that are kept around for every image of a cursor theme.
    Element { id: WeakId, commit: CommitCounter },
    /// Client cursor surfaces commit a new buffer on every `set_cursor`, even when the image
    /// is the same as one shown before, so they are identified by their pixels instead.
    Shm {
        format: wayland_server::protocol::wl_shm::Format,
        width: i32,
        height: i32,
        stride: i32,
        data: Vec<u8>,
    },
}

impl CursorContentKey {
    fn new<R: Renderer, E: RenderElement<R>>(renderer: &mut R, element: &E) -> Option<Self> {
        match element.underlying_storage(renderer)? {
            UnderlyingStorage::Wayland(buffer) => shm::with_buffer_contents(buffer, |ptr, len, data| {
                let expected_len = (data.stride * data.height) as usize;
                if data.offset < 0 || data.offset as usize + expected_len > len {
                    return None;
                }
                let contents =
                    unsafe { std::slice::from_raw_parts(ptr.offset(data.offset as isize), expected_len) };
                Some(CursorContentKey::Shm {
                    format: data.format,
                    width: data.width,
                    height: data.height,
                    stride: data.stride,
                    data: contents.to_vec(),
                })
            })
            .ok()
            .flatten(),
            UnderlyingStorage::SolidColor(_) => None,
            UnderlyingStorage::Memory(_) => Some(CursorContentKey::Element {
                id: element.id().downgrade(),
                commit: element.current_commit(),
            }),
        }
    }

    fn size_bytes(&self) -> usize {
        match self {
            CursorContentKey::Element { .. } => 0,
            CursorContentKey::Shm { data, .. } => data.len(),
        }
    }
}

/// Everything that determines the final contents of a cursor plane buffer.
#[derive(PartialEq)]
struct CursorCacheKey {
    content: CursorContentKey,
    element_size: Size<i32, Physical>,
    plane_size: Size<i32, Physical>,
    src: Rectangle<f64, BufferCoords>,
    element_transform: Transform,
    alpha: f32,
    output_transform: Transform,
    scale: Scale<f64>,
    /// Whether the buffer went through the post-blend cursor transform, see
    /// [`DrmCompositor::set_cursor_buffer_transform_post_blend`].
    post_blend: bool,
}

struct CursorCacheEntry<F: Framebuffer> {
    key: CursorCacheKey,
    buffer: Arc<GbmBuffer>,
    fb: CachedDrmFramebuffer<F>,
    bytes: usize,
}

/// Recently shown cursor plane buffers, ready to be scanned out again.
///
/// Filling a cursor buffer means allocating it, adding a framebuffer, copying or
/// software-rendering the element and running the cursor buffer transform. Moving the
/// pointer across regions that switch between a few cursor images (or showing an animated
/// cursor) repeats that work for the same handful of images, so the finished buffers are
/// kept and re-attached instead. Entries are never written to after insertion, so sharing
/// them with the current or pending frame is fine.
struct CursorBufferCache<F: Framebuffer> {
    /// Most recently used first.
    entries: std::collections::VecDeque<CursorCacheEntry<F>>,
    bytes: usize,
}

impl<F: Framebuffer> CursorBufferCache<F> {
    /// Enough for every frame of a 60 frame animated cursor at 256x256.
    const MAX_BYTES: usize = 16 * 1024 * 1024;

    fn new() -> Self {
        Self {
            entries: Default::default(),
            bytes: 0,
        }
    }

    fn get(&mut self, key: &CursorCacheKey) -> Option<(Arc<GbmBuffer>, CachedDrmFramebuffer<F>)> {
        let pos = self.entries.iter().position(|entry| entry.key == *key)?;
        let entry = self.entries.remove(pos).unwrap();
        let ret = (entry.buffer.clone(), entry.fb.clone());
        self.entries.push_front(entry);
        Some(ret)
    }

    fn insert(&mut self, key: CursorCacheKey, buffer: Arc<GbmBuffer>, fb: CachedDrmFramebuffer<F>) {
        let bytes = key.content.size_bytes() + (key.plane_size.w * key.plane_size.h * 4) as usize;
        self.bytes += bytes;
        self.entries.push_front(CursorCacheEntry {
            key,
            buffer,
            fb,
            bytes,
        });
        while self.bytes > Self::MAX_BYTES && self.entries.len() > 1 {
            let evicted = self.entries.pop_back().unwrap();
            self.bytes -= evicted.bytes;
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    /// Drops the entries filled with one of the two cursor transforms, keeping the other's.
    fn clear_mode(&mut self, post_blend: bool) {
        self.entries.retain(|entry| entry.key.post_blend != post_blend);
        self.bytes = self.entries.iter().map(|entry| entry.bytes).sum();
    }
}

impl<F: Framebuffer> Debug for CursorBufferCache<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CursorBufferCache")
            .field("entries", &self.entries.len())
            .field("bytes", &self.bytes)
            .finish()
    }
}

#[derive(Debug, thiserror::Error, Copy, Clone)]
enum ExportBufferError {
    #[error("the buffer has no underlying storage")]
    NoUnderlyingStorage,
    #[error("exporting the framebuffer failed")]
    ExportFailed,
    #[error("no framebuffer could be exported")]
    Unsupported,
}

impl From<ExportBufferError> for Option<RenderingReason> {
    #[inline]
    fn from(err: ExportBufferError) -> Self {
        if matches!(err, ExportBufferError::ExportFailed) {
            // Export failed could mean the buffer could
            // not be used to add a drm framebuffer. This
            // especially can happen on kmsro devices where
            // a buffer format not usable for scan-out can
            // not be used to add a framebuffer
            // We can try to give the client another chance
            // by announcing a scan-out tranche
            Some(RenderingReason::ScanoutFailed)
        } else {
            // We provide no reason for rendering here as there
            // is no action that can be taken to make it work
            None
        }
    }
}

#[derive(Debug)]
struct OverlayPlaneElementIds {
    plane_ids: Vec<(plane::Handle, Id, Id)>,
}

impl OverlayPlaneElementIds {
    fn from_planes(planes: &Planes) -> Self {
        let overlay_plane_count = planes.overlay.len();

        Self {
            plane_ids: Vec::with_capacity(overlay_plane_count),
        }
    }

    fn plane_id_for_element_id(&mut self, plane: &plane::Handle, element_id: &Id) -> Id {
        // Either get the existing plane id for the plane when the stored element id
        // matches or generate a new Id (and update the element id)
        let existing = self.plane_ids.iter_mut().find(|(p, _, _)| p == plane);
        if let Some((_, plane_id, current_element_id)) = existing {
            if current_element_id != element_id {
                *plane_id = Id::new();
                *current_element_id = element_id.clone();
            }

            plane_id.clone()
        } else {
            let plane_id = Id::new();

            self.plane_ids
                .push((*plane, plane_id.clone(), element_id.clone()));

            plane_id
        }
    }

    fn contains_plane_id(&self, plane_id: &Id) -> bool {
        self.plane_ids.iter().any(|(_, p, _)| p == plane_id)
    }

    fn remove_plane(&mut self, plane: &plane::Handle) {
        self.plane_ids.retain(|(p, _, _)| p != plane);
    }
}

struct PlaneAssignment {
    handle: plane::Handle,
    type_: PlaneType,
}

fn restore_primary_for_composition<'a, E: Element>(
    primary: &mut Option<&'a E>,
    z_index: usize,
    removed: &mut Vec<(usize, &'a E)>,
    states: &mut RenderElementStates,
) {
    if let Some(element) = primary.take() {
        removed.push((z_index, element));
        states.states.remove(element.id());
    }
}

impl From<&PlaneInfo> for PlaneAssignment {
    #[inline]
    fn from(value: &PlaneInfo) -> Self {
        PlaneAssignment {
            handle: value.handle,
            type_: value.type_,
        }
    }
}

struct PendingFrame<A: Allocator, F: ExportFramebuffer<<A as Allocator>::Buffer>, U> {
    frame: CompositorFrameState<A, F>,
    user_data: U,
    presentation_mode: PresentationMode,
}

impl<A, F, U> std::fmt::Debug for PendingFrame<A, F, U>
where
    A: Allocator,
    <A as Allocator>::Buffer: std::fmt::Debug,
    F: ExportFramebuffer<<A as Allocator>::Buffer>,
    <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer: std::fmt::Debug,
    U: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingFrame")
            .field("frame", &self.frame)
            .field("user_data", &self.user_data)
            .finish()
    }
}

struct QueuedFrame<A: Allocator, F: ExportFramebuffer<<A as Allocator>::Buffer>, U> {
    prepared_frame: PreparedFrame<A, F>,
    user_data: U,
}

impl<A, F, U> std::fmt::Debug for QueuedFrame<A, F, U>
where
    A: Allocator,
    <A as Allocator>::Buffer: std::fmt::Debug,
    F: ExportFramebuffer<<A as Allocator>::Buffer>,
    <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer: std::fmt::Debug,
    U: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueuedFrame")
            .field("prepared_frame", &self.prepared_frame)
            .field("user_data", &self.user_data)
            .finish()
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum PreparedFrameKind {
    Full,
    Partial,
}

impl PreparedFrameKind {
    fn for_render(full_update: bool) -> Self {
        if full_update { Self::Full } else { Self::Partial }
    }

    fn can_skip_cursor_only_updates(self, flags: FrameFlags) -> bool {
        self == Self::Partial && flags.contains(FrameFlags::SKIP_CURSOR_ONLY_UPDATES)
    }
}

struct PreparedFrame<A: Allocator, F: ExportFramebuffer<<A as Allocator>::Buffer>> {
    frame: CompositorFrameState<A, F>,
    kind: PreparedFrameKind,
    presentation_mode: PresentationMode,
}

impl<A: Allocator, F: ExportFramebuffer<<A as Allocator>::Buffer>> PreparedFrame<A, F> {
    fn discard_after_disable<U>(
        current: &mut CompositorFrameState<A, F>,
        pending: &mut Option<PendingFrame<A, F, U>>,
        queued: &mut Option<QueuedFrame<A, F, U>>,
        next: &mut Option<Self>,
    ) {
        current
            .planes
            .iter_mut()
            .for_each(|(_, state)| *state = Default::default());
        current.presentation_state = None;
        *pending = None;
        *queued = None;
        *next = None;
    }

    fn stage_vrr_update<U>(
        previous: bool,
        staged: Result<bool, DrmError>,
        reset_pending: &mut bool,
        queued: &mut Option<QueuedFrame<A, F, U>>,
        next: &mut Option<Self>,
    ) -> Result<bool, DrmError> {
        if previous == staged? {
            return Ok(false);
        }

        // A non-modesetting TEST_ONLY can update both software states, leaving
        // commit_pending() false. Only a real flip writes VRR_ENABLED to the CRTC.
        *reset_pending = true;
        // Already prepared frames use the new CRTC state at submission time too.
        // Keep the frame waiting for vblank intact, as it has already been submitted.
        if let Some(queued) = queued {
            queued.prepared_frame.kind = PreparedFrameKind::Full;
        }
        if let Some(next) = next {
            next.kind = PreparedFrameKind::Full;
        }
        Ok(true)
    }

    fn submitted(&mut self, reset_pending: &mut bool, mode: PresentationMode, vrr: bool) {
        if self.kind == PreparedFrameKind::Full {
            *reset_pending = false;
        }
        self.frame.presentation_state = Some(FramePresentationState { mode, vrr });
    }

    #[inline]
    fn is_empty(&self) -> bool {
        // It can happen that we have no changes, but there is a pending commit or
        // we are forced to do a full update in which case we just set the previous state again
        self.kind == PreparedFrameKind::Partial && self.frame.planes.iter().all(|p| p.1.skip)
    }
}

impl<A, F> std::fmt::Debug for PreparedFrame<A, F>
where
    A: Allocator,
    <A as Allocator>::Buffer: std::fmt::Debug,
    F: ExportFramebuffer<<A as Allocator>::Buffer>,
    <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedFrame")
            .field("frame", &self.frame)
            .field("kind", &self.kind)
            .finish()
    }
}

bitflags::bitflags! {
    /// Possible flags for a DMA buffer
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct FrameFlags: u32 {
        /// Allow to realize the frame by scanning out elements on the primary plane
        /// with the same pixel format as the main swapchain
        const ALLOW_PRIMARY_PLANE_SCANOUT = 1;
        /// Allow to realize the frame by scanning out elements on the primary plane
        /// regardless of their format
        const ALLOW_PRIMARY_PLANE_SCANOUT_ANY = 2;
        /// Allow to realize the frame by scanning out elements on overlay planes
        const ALLOW_OVERLAY_PLANE_SCANOUT = 4;
        /// Allow to realize the frame by scanning out elements on cursor planes
        const ALLOW_CURSOR_PLANE_SCANOUT = 8;
        /// Return `EmptyFrame`, if only the cursor plane would have been updated
        const SKIP_CURSOR_ONLY_UPDATES = 16;
        /// Allow to realize the frame by assigning elements on any plane
        const ALLOW_SCANOUT = Self::ALLOW_PRIMARY_PLANE_SCANOUT.bits() | Self::ALLOW_OVERLAY_PLANE_SCANOUT.bits() | Self::ALLOW_CURSOR_PLANE_SCANOUT.bits();
        /// Safe default set of flags
        const DEFAULT = Self::ALLOW_SCANOUT.bits();
    }
}

/// A reference to a frame
#[derive(Debug)]
pub struct FrameRef<'a, U> {
    /// User-data of the frame
    pub user_data: &'a U,

    /// Presentation mode of this frame
    pub presentation_mode: PresentationMode,
}

/// Composite an output using a combination of planes and rendering
///
/// see the [`module docs`](crate::backend::drm::compositor) for more information
#[derive(Debug)]
pub struct DrmCompositor<A, F, U, G>
where
    A: Allocator,
    F: ExportFramebuffer<A::Buffer>,
    <F as ExportFramebuffer<A::Buffer>>::Framebuffer: std::fmt::Debug + Send + Sync + 'static,
    G: AsFd + 'static,
{
    output_mode_source: OutputModeSource,
    surface: Arc<DrmSurface>,
    planes: Planes,
    overlay_plane_element_ids: OverlayPlaneElementIds,
    damage_tracker: OutputDamageTracker,
    primary_is_opaque: bool,
    primary_plane_element_id: Id,
    primary_plane_damage_bag: DamageBag<i32, BufferCoords>,
    /// None means the plane has no FB_DAMAGE_CLIPS property. Property-query failures retain
    /// damage submission until reset, rather than disabling potentially supported damage.
    plane_damage_cache: RefCell<HashMap<plane::Handle, Option<DamageClipsCache<PlaneDamageClips>>>>,
    supports_fencing: bool,
    reset_pending: bool,
    signaled_fence: Option<Arc<OwnedFd>>,

    framebuffer_exporter: F,
    retained_framebuffers: RetainedFramebufferCache<F::Framebuffer>,

    current_frame: CompositorFrameState<A, F>,
    keep_previous_frame_buffer: bool,
    previous_primary_slot: Option<Arc<Slot<A::Buffer>>>,
    pending_frame: Option<PendingFrame<A, F, U>>,
    queued_frame: Option<QueuedFrame<A, F, U>>,
    next_frame: Option<PreparedFrame<A, F>>,

    swapchain: Swapchain<A>,

    cursor_size: Size<i32, Physical>,
    cursor_state: Option<CursorState<G, <F as ExportFramebuffer<A::Buffer>>::Framebuffer>>,

    element_states: IndexMap<Id, ElementState<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>,
    previous_element_states: IndexMap<Id, ElementState<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>,
    opaque_regions: Vec<Rectangle<i32, Physical>>,
    element_opaque_regions_workhouse: Vec<Rectangle<i32, Physical>>,

    plane_color_pipelines: HashMap<plane::Handle, Vec<ColorPipeline>>,
    element_color_transforms: HashMap<Id, Option<ScanoutColorTransform>>,
    deny_untransformed_scanout: bool,
    cursor_buffer_transform: Option<CursorBufferTransform>,
    /// The cursor transform for frames offloading the encode behind blending.
    cursor_buffer_transform_post_blend: Option<CursorBufferTransform>,
    cursor_buffer_transform_dirty: bool,
    /// Whether the cursor plane of the frame being assigned is filled for the post-blend
    /// encode offload.
    cursor_post_blend: bool,
    resolved_color_pipelines: RefCell<
        Vec<(
            plane::Handle,
            DrmFourcc,
            ScanoutColorTransform,
            Option<Arc<ResolvedColorPipeline>>,
        )>,
    >,
    /// The CRTC's `GAMMA_LUT` property and `GAMMA_LUT_SIZE`, if any.
    gamma_lut_prop: Option<(property::Handle, u32)>,
    /// The post-blend encode offload, see [`DrmCompositor::use_post_blend_encode`].
    post_blend: Option<PostBlendState>,
    /// The offload was disabled, but a frame resetting the gamma LUT has not been committed
    /// yet; until then the compositor still owns the CRTC gamma LUT.
    post_blend_draining: bool,
    /// A bypassed primary plane pipeline that resets the CRTC gamma LUT.
    post_blend_reset: Option<Arc<ResolvedColorPipeline>>,
    gamma_pipeline_cache: RefCell<GammaPipelineCache>,

    debug_flags: DebugFlags,
    span: tracing::Span,
}

impl<A, F, U, G> DrmCompositor<A, F, U, G>
where
    A: Allocator,
    <A as Allocator>::Error: std::error::Error + Send + Sync,
    <A as Allocator>::Buffer: AsDmabuf,
    <A::Buffer as AsDmabuf>::Error: std::error::Error + Send + Sync + std::fmt::Debug,
    F: ExportFramebuffer<A::Buffer>,
    <F as ExportFramebuffer<A::Buffer>>::Framebuffer: std::fmt::Debug + Send + Sync + 'static,
    <F as ExportFramebuffer<A::Buffer>>::Error: std::error::Error + Send + Sync,
    G: AsFd + Clone,
{
    /// Initialize a new [`DrmCompositor`].
    ///
    /// The [`OutputModeSource`] can be created from an [`Output`](crate::output::Output), which will automatically track
    /// the output's mode changes. An [`OutputModeSource::Static`] variant should only be used when
    /// manually updating modes using [`DrmCompositor::set_output_mode_source`].
    ///
    /// - `output_mode_source` is used to determine the current mode, scale and transform
    /// - `surface` for the compositor to use. A shared surface can be kept alive across
    ///   construction failures and format probes; dropping the last owner disables its CRTC.
    ///   Only one compositor should submit frames to a shared surface at a time.
    /// - `planes` defines which planes the compositor is allowed to use for direct scan-out.
    ///           `None` will result in the compositor to use all planes as specified by [`DrmSurface::planes`]
    /// - `allocator` used for the primary plane swapchain
    /// - `color_formats` are tested in order until a working configuration is found
    /// - `renderer_formats` as reported by the used renderer, used to build the intersection between
    ///                      the possible scan-out formats of the primary plane and the renderer
    /// - `framebuffer_exporter` is used to create drm framebuffers for the swapchain buffers (and if possible
    ///                          for element buffers) for scan-out
    /// - `cursor_size` as reported by the drm device, used for creating buffer for the cursor plane
    /// - `gbm` device used for creating buffers for the cursor plane, `None` will disable the cursor plane
    #[allow(clippy::too_many_arguments)]
    #[instrument(skip_all)]
    pub fn new(
        output_mode_source: impl Into<OutputModeSource> + Debug,
        surface: impl Into<Arc<DrmSurface>>,
        planes: Option<Planes>,
        mut allocator: A,
        framebuffer_exporter: F,
        color_formats: impl IntoIterator<Item = DrmFourcc>,
        renderer_formats: impl IntoIterator<Item = DrmFormat>,
        cursor_size: Size<u32, BufferCoords>,
        gbm: Option<GbmDevice<G>>,
    ) -> FrameResult<Self, A, F> {
        let surface = surface.into();
        let signaled_fence = match surface.create_syncobj(true) {
            Ok(signaled_syncobj) => match surface.syncobj_to_fd(signaled_syncobj, true) {
                Ok(signaled_fence) => {
                    let _ = surface.destroy_syncobj(signaled_syncobj);
                    Some(Arc::new(signaled_fence))
                }
                Err(err) => {
                    tracing::warn!(?err, "failed to export signaled syncobj");
                    let _ = surface.destroy_syncobj(signaled_syncobj);
                    None
                }
            },
            Err(err) => {
                tracing::warn!(?err, "failed to create signaled syncobj");
                None
            }
        };

        let span = info_span!(
            parent: None,
            "drm_compositor",
            device = ?surface.dev_path(),
            crtc = ?surface.crtc(),
        );

        let output_mode_source = output_mode_source.into();
        let renderer_formats = renderer_formats.into_iter().collect::<Vec<_>>();

        let mut error = None;
        let mut planes = match planes {
            Some(planes) => planes,
            None => surface.planes().clone(),
        };

        // We do not support direct scan-out on legacy
        if surface.is_legacy() {
            planes.cursor.clear();
            planes.overlay.clear();
        }

        // The selection algorithm expects the planes to be ordered form front to back
        planes
            .overlay
            .sort_by_key(|p| std::cmp::Reverse(p.zpos.unwrap_or_default()));

        let driver = surface.get_driver().map_err(|err| {
            FrameError::DrmError(DrmError::Access(AccessError {
                errmsg: "Failed to query drm driver",
                dev: surface.dev_path(),
                source: err,
            }))
        })?;
        // `IN_FENCE_FD` makes commit fail on Nvidia driver
        // https://github.com/NVIDIA/open-gpu-kernel-modules/issues/622
        let is_nvidia = driver.name().to_string_lossy().to_lowercase().contains("nvidia")
            || driver
                .description()
                .to_string_lossy()
                .to_lowercase()
                .contains("nvidia");

        let cursor_size = Size::from((cursor_size.w as i32, cursor_size.h as i32));
        let damage_tracker = OutputDamageTracker::from_mode_source(output_mode_source.clone());
        let supports_fencing = !surface.is_legacy()
            && surface
                .get_driver_capability(DriverCapability::SyncObj)
                .map(|val| val != 0)
                .map_err(|err| {
                    FrameError::DrmError(DrmError::Access(AccessError {
                        errmsg: "Failed to query driver capability",
                        dev: surface.dev_path(),
                        source: err,
                    }))
                })?
            && plane_has_property(&*surface, surface.plane(), "IN_FENCE_FD")?
            && !(is_nvidia && nvidia_drm_version().unwrap_or((0, 0, 0)) < (560, 35, 3));

        for format in color_formats {
            debug!("Testing color format: {}", format);
            match Self::find_supported_format(
                surface.clone(),
                supports_fencing,
                &planes,
                allocator,
                &framebuffer_exporter,
                renderer_formats.clone(),
                format,
            ) {
                Ok((swapchain, is_opaque)) => {
                    let cursor_state = gbm.map(|gbm| {
                        #[cfg(feature = "renderer_pixman")]
                        let pixman_renderer = match PixmanRenderer::new() {
                            Ok(pixman_renderer) => Some(pixman_renderer),
                            Err(err) => {
                                tracing::warn!(?err, "failed to initialize pixman renderer for cursor plane");
                                None
                            }
                        };

                        let cursor_allocator =
                            GbmAllocator::new(gbm.clone(), GbmBufferFlags::CURSOR | GbmBufferFlags::WRITE);
                        let framebuffer_exporter = GbmFramebufferExporter::new(gbm.clone(), NodeFilter::None);
                        CursorState {
                            allocator: cursor_allocator,
                            framebuffer_exporter,
                            previous_output_scale: None,
                            previous_output_transform: None,
                            buffer_cache: CursorBufferCache::new(),
                            #[cfg(feature = "renderer_pixman")]
                            pixman_renderer,
                        }
                    });

                    let overlay_plane_element_ids = OverlayPlaneElementIds::from_planes(&planes);
                    let current_frame = FrameState::from_planes(surface.plane(), &planes);
                    let plane_color_pipelines = discover_plane_color_pipelines(&surface, &planes);

                    let drm_renderer = DrmCompositor {
                        primary_plane_element_id: Id::new(),
                        primary_plane_damage_bag: DamageBag::new(4),
                        plane_damage_cache: RefCell::new(HashMap::new()),
                        primary_is_opaque: is_opaque,
                        reset_pending: true,
                        signaled_fence,
                        current_frame,
                        keep_previous_frame_buffer: false,
                        previous_primary_slot: None,
                        pending_frame: None,
                        queued_frame: None,
                        next_frame: None,
                        swapchain,
                        framebuffer_exporter,
                        retained_framebuffers: RetainedFramebufferCache::default(),
                        cursor_size,
                        cursor_state,
                        surface,
                        damage_tracker,
                        output_mode_source,
                        planes,
                        overlay_plane_element_ids,
                        element_states: IndexMap::new(),
                        previous_element_states: IndexMap::new(),
                        opaque_regions: Vec::new(),
                        element_opaque_regions_workhouse: Vec::new(),
                        plane_color_pipelines,
                        element_color_transforms: HashMap::new(),
                        deny_untransformed_scanout: false,
                        cursor_buffer_transform: None,
                        cursor_buffer_transform_post_blend: None,
                        cursor_buffer_transform_dirty: false,
                        cursor_post_blend: false,
                        resolved_color_pipelines: RefCell::new(Vec::new()),
                        gamma_lut_prop: None,
                        post_blend: None,
                        post_blend_draining: false,
                        post_blend_reset: None,
                        gamma_pipeline_cache: RefCell::default(),
                        supports_fencing,
                        debug_flags: DebugFlags::empty(),
                        span,
                    };

                    return Ok(drm_renderer);
                }
                Err((alloc, err)) => {
                    warn!("Preferred format {} not available: {:?}", format, err);
                    allocator = alloc;
                    error = Some(err);
                }
            }
        }
        Err(error.unwrap())
    }

    /// Initialize a new [`DrmCompositor`] with a pre-selected format.
    ///
    /// The [`OutputModeSource`] can be created from an [`Output`](crate::output::Output), which will automatically track
    /// the output's mode changes. An [`OutputModeSource::Static`] variant should only be used when
    /// manually updating modes using [`DrmCompositor::set_output_mode_source`].
    ///
    /// - `output_mode_source` is used to determine the current mode, scale and transform
    /// - `surface` for the compositor to use
    /// - `planes` defines which planes the compositor is allowed to use for direct scan-out.
    ///   `None` will result in the compositor to use all planes as specified by [`DrmSurface::planes`]
    /// - `allocator` used for the primary plane swapchain
    /// - `framebuffer_exporter` is used to create drm framebuffers for the swapchain buffers (and if possible
    ///   for element buffers) for scan-out
    /// - `code` is the fixed format to initialize the framebuffer with
    /// - `modifiers` is the set of modifiers allowed, when allocating buffers with the specified color format
    /// - `cursor_size` as reported by the drm device, used for creating buffer for the cursor plane
    /// - `gbm` device used for creating buffers for the cursor plane, `None` will disable the cursor plane
    #[allow(clippy::too_many_arguments)]
    pub fn with_format(
        output_mode_source: impl Into<OutputModeSource> + Debug,
        surface: DrmSurface,
        planes: Option<Planes>,
        allocator: A,
        framebuffer_exporter: F,
        code: DrmFourcc,
        modifiers: impl IntoIterator<Item = DrmModifier>,
        cursor_size: Size<u32, BufferCoords>,
        gbm: Option<GbmDevice<G>>,
    ) -> FrameResult<Self, A, F> {
        let signaled_fence = match surface.create_syncobj(true) {
            Ok(signaled_syncobj) => match surface.syncobj_to_fd(signaled_syncobj, true) {
                Ok(signaled_fence) => {
                    let _ = surface.destroy_syncobj(signaled_syncobj);
                    Some(Arc::new(signaled_fence))
                }
                Err(err) => {
                    tracing::warn!(?err, "failed to export signaled syncobj");
                    let _ = surface.destroy_syncobj(signaled_syncobj);
                    None
                }
            },
            Err(err) => {
                tracing::warn!(?err, "failed to create signaled syncobj");
                None
            }
        };

        let span = info_span!(
            parent: None,
            "drm_compositor",
            device = ?surface.dev_path(),
            crtc = ?surface.crtc(),
        );

        let output_mode_source = output_mode_source.into();

        let surface = Arc::new(surface);
        let mut planes = match planes {
            Some(planes) => planes,
            None => surface.planes().clone(),
        };

        // We do not support direct scan-out on legacy
        if surface.is_legacy() {
            planes.cursor.clear();
            planes.overlay.clear();
        }

        // The selection algorithm expects the planes to be ordered form front to back
        planes
            .overlay
            .sort_by_key(|p| std::cmp::Reverse(p.zpos.unwrap_or_default()));

        let driver = surface.get_driver().map_err(|err| {
            FrameError::DrmError(DrmError::Access(AccessError {
                errmsg: "Failed to query drm driver",
                dev: surface.dev_path(),
                source: err,
            }))
        })?;
        // `IN_FENCE_FD` makes commit fail on Nvidia driver
        // https://github.com/NVIDIA/open-gpu-kernel-modules/issues/622
        let is_nvidia = driver.name().to_string_lossy().to_lowercase().contains("nvidia")
            || driver
                .description()
                .to_string_lossy()
                .to_lowercase()
                .contains("nvidia");

        let cursor_size = Size::from((cursor_size.w as i32, cursor_size.h as i32));
        let damage_tracker = OutputDamageTracker::from_mode_source(output_mode_source.clone());
        let supports_fencing = !surface.is_legacy()
            && surface
                .get_driver_capability(DriverCapability::SyncObj)
                .map(|val| val != 0)
                .map_err(|err| {
                    FrameError::DrmError(DrmError::Access(AccessError {
                        errmsg: "Failed to query driver capability",
                        dev: surface.dev_path(),
                        source: err,
                    }))
                })?
            && plane_has_property(&*surface, surface.plane(), "IN_FENCE_FD")?
            && !(is_nvidia && nvidia_drm_version().unwrap_or((0, 0, 0)) < (560, 35, 3));

        let (swapchain, is_opaque) = Self::test_format(
            &surface,
            supports_fencing,
            &planes,
            allocator,
            &framebuffer_exporter,
            code,
            modifiers,
        )
        .map_err(|(_, err)| err)?;

        let cursor_state = gbm.map(|gbm| {
            #[cfg(feature = "renderer_pixman")]
            let pixman_renderer = match PixmanRenderer::new() {
                Ok(pixman_renderer) => Some(pixman_renderer),
                Err(err) => {
                    tracing::warn!(?err, "failed to initialize pixman renderer for cursor plane");
                    None
                }
            };

            let cursor_allocator =
                GbmAllocator::new(gbm.clone(), GbmBufferFlags::CURSOR | GbmBufferFlags::WRITE);
            let framebuffer_exporter = GbmFramebufferExporter::new(gbm.clone(), NodeFilter::None);
            CursorState {
                allocator: cursor_allocator,
                framebuffer_exporter,
                previous_output_scale: None,
                previous_output_transform: None,
                buffer_cache: CursorBufferCache::new(),
                #[cfg(feature = "renderer_pixman")]
                pixman_renderer,
            }
        });

        let overlay_plane_element_ids = OverlayPlaneElementIds::from_planes(&planes);
        let current_frame = FrameState::from_planes(surface.plane(), &planes);
        let plane_color_pipelines = discover_plane_color_pipelines(&surface, &planes);

        let drm_renderer = DrmCompositor {
            primary_plane_element_id: Id::new(),
            primary_plane_damage_bag: DamageBag::new(4),
            plane_damage_cache: RefCell::new(HashMap::new()),
            primary_is_opaque: is_opaque,
            reset_pending: true,
            signaled_fence,
            current_frame,
            keep_previous_frame_buffer: false,
            previous_primary_slot: None,
            pending_frame: None,
            queued_frame: None,
            next_frame: None,
            swapchain,
            framebuffer_exporter,
            retained_framebuffers: RetainedFramebufferCache::default(),
            cursor_size,
            cursor_state,
            surface,
            damage_tracker,
            output_mode_source,
            planes,
            overlay_plane_element_ids,
            element_states: IndexMap::new(),
            previous_element_states: IndexMap::new(),
            opaque_regions: Vec::new(),
            element_opaque_regions_workhouse: Vec::new(),
            plane_color_pipelines,
            element_color_transforms: HashMap::new(),
            deny_untransformed_scanout: false,
            cursor_buffer_transform: None,
            cursor_buffer_transform_post_blend: None,
            cursor_buffer_transform_dirty: false,
            cursor_post_blend: false,
            resolved_color_pipelines: RefCell::new(Vec::new()),
            gamma_lut_prop: None,
            post_blend: None,
            post_blend_draining: false,
            post_blend_reset: None,
            gamma_pipeline_cache: RefCell::default(),
            supports_fencing,
            debug_flags: DebugFlags::empty(),
            span,
        };

        Ok(drm_renderer)
    }

    fn test_format(
        drm: &DrmSurface,
        supports_fencing: bool,
        planes: &Planes,
        allocator: A,
        framebuffer_exporter: &F,
        code: DrmFourcc,
        modifiers: impl IntoIterator<Item = DrmModifier>,
    ) -> Result<(Swapchain<A>, bool), (A, FrameErrorType<A, F>)> {
        let modifiers = modifiers.into_iter().collect::<IndexSet<_>>();
        let mut plane_formats = drm.plane_info().formats.iter().copied().collect::<IndexSet<_>>();

        let opaque_code = get_opaque(code).unwrap_or(code);
        if !plane_formats
            .iter()
            .any(|fmt| fmt.code == code || fmt.code == opaque_code)
        {
            return Err((allocator, FrameError::NoSupportedPlaneFormat));
        }
        plane_formats.retain(|fmt| fmt.code == code || fmt.code == opaque_code);

        if plane_formats.is_empty() {
            return Err((allocator, FrameError::NoSupportedPlaneFormat));
        }

        let plane_modifiers = plane_formats
            .iter()
            .map(|fmt| fmt.modifier)
            .collect::<IndexSet<_>>();

        let swapchain_modifiers = plane_modifiers
            .intersection(&modifiers)
            .copied()
            .collect::<Vec<_>>();

        if swapchain_modifiers.is_empty() {
            return Err((allocator, FrameError::NoSupportedPlaneFormat));
        }

        let mode = drm.pending_mode();

        let mut swapchain: Swapchain<A> = Swapchain::new(
            allocator,
            mode.size().0 as u32,
            mode.size().1 as u32,
            code,
            swapchain_modifiers,
        );

        // Test format
        let buffer = match swapchain.acquire() {
            Ok(buffer) => buffer.unwrap(),
            Err(err) => return Err((swapchain.allocator, FrameError::Allocator(err))),
        };

        let dmabuf = match buffer.export() {
            Ok(dmabuf) => dmabuf,
            Err(err) => {
                return Err((swapchain.allocator, FrameError::AsDmabufError(err)));
            }
        };

        let use_opaque = !plane_formats.iter().any(|f| f.code == code);
        let fb_buffer = match framebuffer_exporter.add_framebuffer(
            drm.device_fd(),
            ExportBuffer::Allocator(&buffer),
            use_opaque,
        ) {
            Ok(Some(fb_buffer)) => fb_buffer,
            Ok(None) => return Err((swapchain.allocator, FrameError::NoFramebuffer)),
            Err(err) => return Err((swapchain.allocator, FrameError::FramebufferExport(err))),
        };
        buffer
            .userdata()
            .insert_if_missing_threadsafe(|| CachedDrmFramebuffer::new(DrmFramebuffer::Exporter(fb_buffer)));

        let mode = drm.pending_mode();
        let handle = buffer
            .userdata()
            .get::<CachedDrmFramebuffer<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>()
            .unwrap()
            .clone();

        let mode_size = Size::from((mode.size().0 as i32, mode.size().1 as i32));

        let mut current_frame_state = FrameState::from_planes(drm.plane(), planes);
        let plane_claim = match drm.claim_plane(drm.plane()) {
            Some(claim) => claim,
            None => {
                warn!("failed to claim primary plane",);
                return Err((swapchain.allocator, FrameError::PrimaryPlaneClaimFailed));
            }
        };

        let plane_state = PlaneState {
            skip: false,
            needs_test: true,
            element_state: None,
            config: Some(PlaneConfig {
                properties: PlaneProperties {
                    src: Rectangle::from_size(dmabuf.size()).to_f64(),
                    dst: Rectangle::from_size(mode_size),
                    transform: Transform::Normal,
                    alpha: 1.0,
                    format: buffer.format(),
                },
                buffer: DrmScanoutBuffer {
                    buffer: ScanoutBuffer::Swapchain(Arc::new(buffer)),
                    fb: handle,
                },
                damage_clips: None,
                plane_claim,
                sync: None,
                color_pipeline: None,
            }),
        };

        match current_frame_state.test_state(
            drm,
            supports_fencing,
            drm.plane(),
            plane_state,
            true,
            PresentationMode::VSync,
        ) {
            Ok(_) => Ok((swapchain, use_opaque)),
            Err(err) => {
                warn!(
                    "Mode-setting failed with buffer format {:?}: {}",
                    dmabuf.format(),
                    err
                );
                Err((swapchain.allocator, err.into()))
            }
        }
    }

    fn find_supported_format(
        drm: Arc<DrmSurface>,
        supports_fencing: bool,
        planes: &Planes,
        allocator: A,
        framebuffer_exporter: &F,
        mut renderer_formats: Vec<DrmFormat>,
        code: DrmFourcc,
    ) -> Result<(Swapchain<A>, bool), (A, FrameErrorType<A, F>)> {
        // select a format
        let mut plane_formats = drm.plane_info().formats.iter().copied().collect::<IndexSet<_>>();

        let opaque_code = get_opaque(code).unwrap_or(code);
        if !plane_formats
            .iter()
            .any(|fmt| fmt.code == code || fmt.code == opaque_code)
        {
            return Err((allocator, FrameError::NoSupportedPlaneFormat));
        }
        plane_formats.retain(|fmt| fmt.code == code || fmt.code == opaque_code);
        renderer_formats.retain(|fmt| fmt.code == code);

        trace!("Plane formats: {:?}", plane_formats);
        trace!("Renderer formats: {:?}", renderer_formats);

        let plane_modifiers = plane_formats
            .iter()
            .map(|fmt| fmt.modifier)
            .collect::<IndexSet<_>>();
        let renderer_modifiers = renderer_formats
            .iter()
            .map(|fmt| fmt.modifier)
            .collect::<IndexSet<_>>();
        debug!(
            "Remaining intersected modifiers: {:?}",
            plane_modifiers
                .intersection(&renderer_modifiers)
                .collect::<IndexSet<_>>()
        );

        if plane_formats.is_empty() {
            return Err((allocator, FrameError::NoSupportedPlaneFormat));
        } else if renderer_formats.is_empty() {
            return Err((allocator, FrameError::NoSupportedRendererFormat));
        }

        let formats = {
            // Special case: if a format supports explicit LINEAR (but no implicit Modifiers)
            // and the other doesn't support any modifier, force Implicit.
            // This should at least result in a working pipeline possibly with a linear buffer,
            // but we cannot be sure.
            if (plane_formats.len() == 1
                && plane_formats.iter().next().unwrap().modifier == DrmModifier::Invalid
                && renderer_formats
                    .iter()
                    .all(|x| x.modifier != DrmModifier::Invalid)
                && renderer_formats.iter().any(|x| x.modifier == DrmModifier::Linear))
                || (renderer_formats.len() == 1
                    && renderer_formats.first().unwrap().modifier == DrmModifier::Invalid
                    && plane_formats.iter().all(|x| x.modifier != DrmModifier::Invalid)
                    && plane_formats.iter().any(|x| x.modifier == DrmModifier::Linear))
            {
                vec![DrmFormat {
                    code,
                    modifier: DrmModifier::Invalid,
                }]
            } else {
                plane_modifiers
                    .intersection(&renderer_modifiers)
                    .cloned()
                    .map(|modifier| DrmFormat { code, modifier })
                    .collect::<Vec<_>>()
            }
        };

        debug!("Testing Formats: {:?}", formats);

        let modifiers = formats.iter().map(|x| x.modifier).collect::<Vec<_>>();

        let (swapchain, use_opaque) = Self::test_format(
            &drm,
            supports_fencing,
            planes,
            allocator,
            framebuffer_exporter,
            code,
            modifiers,
        )?;

        Ok((swapchain, use_opaque))
    }

    /// Acquires a writable composition target only once a frame needs it.
    fn acquire_primary_plane_state(
        &mut self,
        current_size: Size<i32, Physical>,
    ) -> FrameResult<PlaneState<A::Buffer, F::Framebuffer>, A, F> {
        let primary_plane_buffer = self
            .swapchain
            .acquire()
            .map_err(FrameError::Allocator)?
            .ok_or(FrameError::NoFreeSlotsError)?;

        // It is safe to call export multiple times as the Slot will cache the dmabuf for us
        let dmabuf = primary_plane_buffer.export().map_err(FrameError::AsDmabufError)?;

        // Let's check if we already have a cached framebuffer for this Slot, if not try to export
        // it and use the Slot userdata to cache it
        let maybe_buffer = primary_plane_buffer
            .userdata()
            .get::<CachedDrmFramebuffer<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>();
        if maybe_buffer.is_none() {
            let fb_buffer = self
                .framebuffer_exporter
                .add_framebuffer(
                    self.surface.device_fd(),
                    ExportBuffer::Allocator(&primary_plane_buffer),
                    self.primary_is_opaque,
                )
                .map_err(FrameError::FramebufferExport)?
                .ok_or(FrameError::NoFramebuffer)?;
            primary_plane_buffer.userdata().insert_if_missing_threadsafe(|| {
                CachedDrmFramebuffer::new(DrmFramebuffer::Exporter(fb_buffer))
            });
        }

        // This unwrap is safe as we error out above if we were unable to export a framebuffer
        let fb = primary_plane_buffer
            .userdata()
            .get::<CachedDrmFramebuffer<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>()
            .unwrap()
            .clone();

        // We want to make sure we can actually scan-out the primary plane, so
        // explicitly set skip to false
        let plane_claim = self.surface.claim_plane(self.surface.plane()).ok_or_else(|| {
            error!("failed to claim primary plane");
            FrameError::PrimaryPlaneClaimFailed
        })?;
        let state: PlaneState<
            <A as Allocator>::Buffer,
            <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer,
        > = PlaneState {
            skip: false,
            needs_test: false,
            element_state: None,
            config: Some(PlaneConfig {
                properties: PlaneProperties {
                    src: Rectangle::from_size(dmabuf.size()).to_f64(),
                    dst: Rectangle::from_size(current_size),
                    // NOTE: We do not apply the transform to the primary plane as this is handled by the dtr/renderer
                    transform: Transform::Normal,
                    alpha: 1.0,
                    format: primary_plane_buffer.format(),
                },
                buffer: DrmScanoutBuffer {
                    buffer: ScanoutBuffer::Swapchain(Arc::new(primary_plane_buffer)),
                    fb,
                },
                damage_clips: None,
                plane_claim,
                sync: None,
                color_pipeline: self.with_post_blend_reset(None),
            }),
        };

        Ok(state)
    }

    /// Render the next frame
    ///
    /// - `elements` for this frame in front-to-back order
    /// - `frame_flags` specifies techniques allowed to realize the frame
    #[instrument(level = "trace", parent = &self.span, skip_all)]
    #[profiling::function]
    pub fn render_frame<'a, R, E>(
        &mut self,
        renderer: &mut R,
        elements: &'a [E],
        clear_color: impl Into<Color32F>,
        frame_flags: FrameFlags,
        presentation_mode: PresentationMode,
    ) -> Result<RenderFrameResult<'a, A::Buffer, F::Framebuffer, E>, RenderFrameErrorType<A, F, R>>
    where
        E: RenderElement<R>,
        R: Renderer + Bind<Dmabuf>,
        R::TextureId: Texture + 'static,
    {
        self.render_frame_with_composition(
            renderer,
            elements,
            clear_color,
            frame_flags,
            presentation_mode,
            |tracker, renderer, target, age, elements, clear| {
                tracker.render_output(renderer, target, age, elements, clear)
            },
        )
    }

    /// Like [`Self::render_frame`], with a custom composition pass for the primary plane.
    ///
    /// The callback runs only when a swapchain buffer is needed, after plane assignment.
    /// Render the supplied elements with the supplied tracker and buffer age. A post-processing
    /// pass must update the same damage on the target and return its final completion fence
    /// together with the original element states.
    #[profiling::function]
    pub fn render_frame_with_composition<'a, R, E>(
        &mut self,
        renderer: &mut R,
        elements: &'a [E],
        clear_color: impl Into<Color32F>,
        frame_flags: FrameFlags,
        presentation_mode: PresentationMode,
        compose: impl for<'d> FnOnce(
            &'d mut OutputDamageTracker,
            &mut R,
            &mut R::Framebuffer<'_>,
            usize,
            &[DrmRenderElements<'a, R, E>],
            Color32F,
        )
            -> Result<RenderOutputResult<'d>, OutputDamageTrackerError<R::Error>>,
    ) -> Result<RenderFrameResult<'a, A::Buffer, F::Framebuffer, E>, RenderFrameErrorType<A, F, R>>
    where
        E: RenderElement<R>,
        R: Renderer + Bind<Dmabuf>,
        R::TextureId: Texture + 'static,
    {
        let mut clear_color = clear_color.into();

        if !self.surface.is_active() {
            return Err(RenderFrameErrorType::<A, F, R>::PrepareFrame(
                FrameError::DrmError(DrmError::DeviceInactive),
            ));
        }

        // Just reset any next state, this will put
        // any already acquired slot back to the swapchain
        std::mem::drop(self.next_frame.take());

        // A full update can submit the previous framebuffer even without pixel damage.
        let kind = PreparedFrameKind::for_render(self.reset_pending || self.surface.commit_pending());
        let allow_partial_update = kind == PreparedFrameKind::Partial;
        // Full commits also test pending connector and CRTC properties. An async flip
        // only tests the framebuffer and cannot be used for these submissions.
        let presentation_mode = if allow_partial_update {
            presentation_mode
        } else {
            PresentationMode::VSync
        };

        let (current_size, output_scale, output_transform) = (&self.output_mode_source)
            .try_into()
            .map_err(OutputDamageTrackerError::OutputNoMode)?;

        // Output transform is specified in surface-rotation, so inversion gives us the
        // render transform for the output itself.
        let output_transform = output_transform.invert();

        // Geometry of the output derived from the output mode including the transform
        // This is used to calculate the intersection between elements and the output.
        // The renderer (and also the logic for direct scan-out) will take care of the
        // actual transform during rendering
        let output_geometry: Rectangle<_, Physical> =
            Rectangle::from_size(output_transform.transform_size(current_size));

        let mut opaque_regions: Vec<Rectangle<i32, Physical>> = std::mem::take(&mut self.opaque_regions);
        std::mem::swap(&mut self.previous_element_states, &mut self.element_states);
        let mut element_states = std::mem::take(&mut self.element_states);
        element_states.reserve(std::cmp::min(elements.len(), self.planes.overlay.len()));
        let mut render_element_states = RenderElementStates {
            states: HashMap::with_capacity(elements.len()),
        };

        // So first we want to create a clean state, for that we have to reset all overlay and cursor planes
        // to nothing. We only want to test if the primary plane alone can be used for scan-out.
        let mut next_frame_state: FrameState<
            <A as Allocator>::Buffer,
            <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer,
        > = {
            let previous_state = self
                .pending_frame
                .as_ref()
                .map(|pending| &pending.frame)
                .unwrap_or(&self.current_frame);

            // This will create an empty frame state, all planes are skipped by default
            let mut next_frame_state = FrameState::from_planes(self.surface.plane(), &self.planes);

            // We want to set skip to false on all planes that previously had something assigned so that
            // they get cleared when they are not longer used
            for (handle, plane_state) in next_frame_state.planes.iter_mut() {
                let reset_state = previous_state
                    .plane_state(*handle)
                    .map(|state| state.config.is_some())
                    .unwrap_or(false);

                if reset_state {
                    plane_state.skip = false;
                }
            }

            next_frame_state
        };

        // A previous direct-scanout buffer is a valid TEST_ONLY placeholder while
        // assigning planes. It is never rendered into or submitted for the new frame:
        // either assignment replaces it, or a writable swapchain slot is acquired below.
        let previous_primary = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame)
            .plane_state(self.surface.plane());
        let placeholder = previous_primary
            .filter(|state| {
                allow_partial_update
                    // Restricted scanout compares the candidate with the actual slot,
                    // including its modifier, so acquire it before assigning planes.
                    && frame_flags.contains(FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT_ANY)
                    && state
                        .buffer()
                        .is_some_and(|buffer| !matches!(buffer.buffer, ScanoutBuffer::Swapchain(_)))
            })
            .cloned();
        let used_placeholder = placeholder.is_some();
        let mut primary_plane_state = None;
        let initial_primary = if let Some(mut placeholder) = placeholder {
            placeholder.skip = false;
            placeholder.needs_test = false;
            placeholder.element_state = None;
            placeholder
        } else {
            let state = self.acquire_primary_plane_state(current_size)?;
            primary_plane_state = Some(state.clone());
            state
        };
        next_frame_state.set_state(self.surface.plane(), initial_primary);

        // This holds all elements that are visible on the output
        // A element is considered visible if it intersects with the output geometry
        // AND is not completely hidden behind opaque regions
        let mut output_elements: Vec<(&'a E, Rectangle<i32, Physical>, usize, bool)> =
            Vec::with_capacity(elements.len());

        let mut element_opaque_regions_workhouse = std::mem::take(&mut self.element_opaque_regions_workhouse);
        for (index, element) in elements.iter().enumerate() {
            let element_id = element.id();
            let element_geometry = element.geometry(output_scale);
            let element_loc = element_geometry.loc;

            // First test if the element overlaps with the output
            // if not we can skip it
            let element_output_geometry = match element_geometry.intersection(output_geometry) {
                Some(geo) => geo,
                None => continue,
            };

            // Then test if the element is completely hidden behind opaque regions
            element_opaque_regions_workhouse.clear();
            element_opaque_regions_workhouse.push(element_output_geometry);
            element_opaque_regions_workhouse = Rectangle::subtract_rects_many_in_place(
                element_opaque_regions_workhouse,
                opaque_regions.iter().copied(),
            );
            let element_visible_area = element_opaque_regions_workhouse
                .iter()
                .fold(0usize, |acc, item| acc + (item.size.w * item.size.h) as usize);

            if element_visible_area == 0 {
                // No need to draw a completely hidden element
                trace!("skipping completely obscured element {:?}", element.id());

                // We allow multiple instance of a single element, so do not
                // override the state if we already have one
                if !render_element_states.states.contains_key(element_id) {
                    render_element_states
                        .states
                        .insert(element_id.clone(), RenderElementState::skipped());
                }
                continue;
            }

            let element_opaque_regions = element.opaque_regions(output_scale);
            element_opaque_regions_workhouse.clear();
            element_opaque_regions_workhouse.push(element_output_geometry);
            element_opaque_regions_workhouse = Rectangle::subtract_rects_many_in_place(
                element_opaque_regions_workhouse,
                element_opaque_regions.iter().copied(),
            );
            let element_is_opaque = element_opaque_regions_workhouse.is_empty();

            opaque_regions.extend(
                element_opaque_regions
                    .into_iter()
                    .map(|mut region| {
                        region.loc += element_loc;
                        region
                    })
                    .filter_map(|geo| geo.intersection(output_geometry)),
            );

            // If the element is completely opaque and spans the whole output nothing below
            // will be visible. In this case we can short-cut the whole loop and just mark all
            // remaining elements as skipped.
            //
            // We also use this to special case for single pixel buffers that span the whole
            // output. If the last visible element is a solid color we can override the clear
            // color and remove the element completely. This will make the element directly above
            // this element the last element, enabling direct scan-out on the primary plane for it.
            if element_is_opaque && element_output_geometry.contains_rect(output_geometry) {
                let element_color = element
                    .underlying_storage(renderer)
                    .and_then(|storage| match storage {
                        UnderlyingStorage::Wayland(buffer) => {
                            single_pixel_buffer::get_single_pixel_buffer(buffer)
                                .ok()
                                .map(|spb| Color32F::from(spb.rgba32f()))
                        }
                        UnderlyingStorage::SolidColor(color) => Some(color),
                        _ => None,
                    });

                if let Some(color) = element_color {
                    clear_color = color;

                    render_element_states
                        .states
                        .entry(element_id.clone())
                        .and_modify(|state| {
                            if matches!(state.presentation_state, RenderElementPresentationState::Skipped) {
                                *state = RenderElementState::rendered(element_visible_area);
                            } else {
                                state.visible_area += element_visible_area;
                            }
                        })
                        .or_insert_with(|| RenderElementState::rendered(element_visible_area));
                } else {
                    output_elements.push((
                        element,
                        element_geometry,
                        element_visible_area,
                        element_is_opaque,
                    ));
                }

                for element in elements.iter().skip(index + 1) {
                    let element_id = element.id();
                    // We allow multiple instance of a single element, so do not
                    // override the state if we already have one
                    if !render_element_states.states.contains_key(element_id) {
                        render_element_states
                            .states
                            .insert(element_id.clone(), RenderElementState::skipped());
                    }
                }
                break;
            }

            output_elements.push((element, element_geometry, element_visible_area, element_is_opaque));
        }
        self.element_opaque_regions_workhouse = element_opaque_regions_workhouse;

        // The CRTC gamma LUT of the post-blend encode offload applies to the cursor plane too, so
        // the cursor has to be filled for it before we know whether the primary plane will
        // actually offload. Decide up front whether this frame is a candidate: the bottom
        // element covers the output and needs the offload, with at most a cursor above it.
        // If the primary plane ends up not offloading, the cursor is filled again below.
        self.cursor_post_blend = self.cursor_buffer_transform_post_blend.is_some()
            && frame_flags.intersects(
                FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT | FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT_ANY,
            )
            && match output_elements.as_slice() {
                [(bottom, geometry, _, _)] | [(_, _, _, _), (bottom, geometry, _, _)] => {
                    (output_elements.len() == 1 || output_elements[0].0.kind() == Kind::Cursor)
                        && geometry.contains_rect(output_geometry)
                        && self
                            .post_blend
                            .as_ref()
                            .is_some_and(|state| state.transforms.contains_key(bottom.id()))
                        && bottom
                            .underlying_storage(renderer)
                            .and_then(|storage| match storage {
                                UnderlyingStorage::Wayland(buffer) => {
                                    get_dmabuf(buffer).ok().map(|dmabuf| dmabuf.format().code)
                                }
                                UnderlyingStorage::Memory(_) | UnderlyingStorage::SolidColor(_) => None,
                            })
                            .is_some_and(|format| {
                                self.scanout_color_pipeline(bottom.id(), self.surface.plane(), format)
                                    .is_err()
                            })
                }
                _ => false,
            };

        // This will hold the element that has been selected for direct scan-out on
        // the primary plane if any
        let mut primary_plane_scanout_element: Option<&'a E> = None;
        // This will hold all elements that have been assigned to the primary plane
        // for rendering
        let mut primary_plane_elements: Vec<&'a E> = Vec::with_capacity(elements.len());
        // This will hold the element per plane that has been assigned to a overlay/underlay
        // plane for direct scan-out
        let mut overlay_plane_elements: IndexMap<plane::Handle, &'a E> =
            IndexMap::with_capacity(self.planes.overlay.len());
        // This will hold the element assigned on the cursor plane if any
        let mut cursor_plane_element: Option<&'a E> = None;

        let output_elements_len = output_elements.len();
        for (index, (element, element_geometry, element_visible_area, element_is_opaque)) in
            output_elements.iter().enumerate()
        {
            let element_id = element.id();
            let element_geometry = *element_geometry;
            let remaining_elements = output_elements_len - index;
            let element_is_opaque = *element_is_opaque;

            // Check if we found our last item, we can try to do
            // direct scan-out on the primary plane
            // If we already assigned an element to
            // an underlay plane we will have a hole punch element
            // on the primary plane, this will disable direct scan-out
            // on the primary plane.
            let try_assign_primary_plane = if remaining_elements == 1 && primary_plane_elements.is_empty() {
                let crtc_background_matches_clear_color =
                    (clear_color.r() == 0f32 && clear_color.g() == 0f32 && clear_color.b() == 0f32)
                        || clear_color.a() == 0f32;
                let element_spans_complete_output = element_geometry.contains_rect(output_geometry);
                let overlaps_with_underlay = self
                    .planes
                    .overlay
                    .iter()
                    .filter(|p| {
                        p.zpos.unwrap_or_default() < self.surface.plane_info().zpos.unwrap_or_default()
                    })
                    .any(|p| next_frame_state.overlaps(p.handle, element_geometry));
                !overlaps_with_underlay
                    && (crtc_background_matches_clear_color
                        || (element_spans_complete_output && element_is_opaque))
            } else {
                false
            };

            match self.try_assign_element(
                renderer,
                *element,
                index,
                element_geometry,
                element_is_opaque,
                &mut element_states,
                &primary_plane_elements,
                output_scale,
                &mut next_frame_state,
                output_transform,
                output_geometry,
                try_assign_primary_plane,
                frame_flags,
                presentation_mode,
            ) {
                Ok(direct_scan_out_plane) => {
                    match direct_scan_out_plane.type_ {
                        drm::control::PlaneType::Overlay => {
                            overlay_plane_elements.insert(direct_scan_out_plane.handle, element);
                        }
                        drm::control::PlaneType::Primary => primary_plane_scanout_element = Some(element),
                        drm::control::PlaneType::Cursor => cursor_plane_element = Some(element),
                    }

                    if let Some(state) = render_element_states.states.get_mut(element_id) {
                        state.presentation_state = if presentation_mode == PresentationMode::Async {
                            RenderElementPresentationState::Async
                        } else {
                            RenderElementPresentationState::ZeroCopy
                        };
                        state.visible_area += element_visible_area;
                    } else if presentation_mode == PresentationMode::Async {
                        render_element_states.states.insert(
                            element_id.clone(),
                            RenderElementState::zero_copy_async(*element_visible_area),
                        );
                    } else {
                        render_element_states.states.insert(
                            element_id.clone(),
                            RenderElementState::zero_copy(*element_visible_area),
                        );
                    }
                }
                Err(reason) => {
                    if let Some(reason) = reason {
                        if !render_element_states.states.contains_key(element_id) {
                            render_element_states.states.insert(
                                element_id.clone(),
                                RenderElementState::rendering_with_reason(reason),
                            );
                        }
                    }

                    primary_plane_elements.push(element);
                }
            }
        }

        // Assignment did not produce a new primary scanout candidate. Replace any
        // placeholder before testing the complete state or starting rendering.
        if primary_plane_scanout_element.is_none() && primary_plane_state.is_none() {
            let state = self.acquire_primary_plane_state(current_size)?;
            next_frame_state.set_state(self.surface.plane(), state.clone());
            primary_plane_state = Some(state);
            // Auxiliary planes were tested with the previous scanout buffer, not
            // this composition target. Revalidate the complete combination.
            next_frame_state.mark_configured_planes_for_test();
        }

        // Cleanup old state (e.g. old dmabuffers)
        for element_state in element_states.values_mut() {
            element_state.fb_cache.cleanup();
        }
        self.retained_framebuffers.cleanup();
        self.element_states = element_states;
        self.previous_element_states.clear();
        opaque_regions.clear();
        self.opaque_regions = opaque_regions;

        let previous_state = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame);

        // Check if the next frame state is fully compatible with the previous frame state.
        // If not do a single atomic commit test and when that fails render everything that failed
        // the test on the primary plane. This will also automatically correct any mistake we made
        // during plane assignment and start the full test cycle on the next frame.
        if let Err(err) = next_frame_state.test_state_complete(
            previous_state,
            &self.surface,
            self.supports_fencing,
            false,
            allow_partial_update,
            presentation_mode,
        ) {
            debug!(?err, "atomic test failed for frame, resetting frame");

            // With deferred acquisition, even individually accepted auxiliary
            // planes may depend on the placeholder's format/color pipeline.
            // Falling back to a new primary target must also composite those
            // elements; no combination tested only against the placeholder survives.
            if used_placeholder {
                next_frame_state.mark_element_planes_for_fallback();
            }

            let mut removed_overlay_elements: Vec<(usize, &E)> = Vec::with_capacity(
                next_frame_state
                    .planes
                    .iter()
                    .filter(|(_, state)| state.needs_test)
                    .count(),
            );
            for (plane, state) in next_frame_state.planes.iter_mut() {
                // We can skip everything that is known to work already
                if !state.needs_test {
                    continue;
                }

                // Check if the element we are potentially going to remove is
                // on the primary plane, cursor plane or an overlay plane
                let element = if *plane == self.surface.plane() {
                    primary_plane_scanout_element.take()
                } else if self.planes.cursor.iter().any(|p| *plane == p.handle) {
                    cursor_plane_element.take()
                } else {
                    overlay_plane_elements.shift_remove(plane)
                };

                // If we have no element on this plane skip the rest
                let Some(element) = element else {
                    continue;
                };

                // Reset the plane config and state
                state.config = None;
                state.skip = false;
                state.needs_test = false;
                let element_z_index = state.element_state.take().map(|s| s.z_index).unwrap_or_default();
                removed_overlay_elements.push((element_z_index, element));
                // Note: This might not be completely correct if the same element is present
                // multiple times and only gets removed once. But this is pretty unlikely to
                // happen and will only result in reporting wrong visible area size and scan-out state
                // for a single frame.
                render_element_states.states.remove(element.id());
            }

            // If we removed any element from some plane we have
            // to make sure we actually have a slot on the primary
            // plane we can render into
            if !removed_overlay_elements.is_empty() {
                // A failed overlay can force composition even when the primary
                // candidate itself passed. Its buffer will be replaced too, so
                // preserve that element in the rendered stack and revoke ZeroCopy.
                let z_index = next_frame_state
                    .plane_state(self.surface.plane())
                    .and_then(|state| state.element_state.as_ref())
                    .map(|state| state.z_index)
                    .unwrap_or(output_elements_len);
                restore_primary_for_composition(
                    &mut primary_plane_scanout_element,
                    z_index,
                    &mut removed_overlay_elements,
                    &mut render_element_states,
                );
                let state = match primary_plane_state.take() {
                    Some(state) => state,
                    None => self.acquire_primary_plane_state(current_size)?,
                };
                next_frame_state.set_state(self.surface.plane(), state);
            }

            removed_overlay_elements.sort_by_key(|(z_index, _)| *z_index);
            primary_plane_elements = removed_overlay_elements
                .into_iter()
                .map(|(_, element)| element)
                .chain(primary_plane_elements.into_iter())
                .collect();
        }

        let previous_state = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame);

        // If a plane has been moved or no longer has a buffer we need to report that as damage
        for (handle, previous_plane_state) in previous_state.planes.iter() {
            // plane has been removed, so remove the plane from the plane id cache
            if previous_plane_state.config.is_some()
                && next_frame_state
                    .plane_state(*handle)
                    .as_ref()
                    .and_then(|state| state.config.as_ref())
                    .is_none()
            {
                self.overlay_plane_element_ids.remove_plane(handle);
            }
        }

        // A cursor filled for the post-blend encode offload is only correct if the primary plane
        // offloads; otherwise fill it again for the output's signal, or composite it.
        if self.cursor_post_blend {
            self.cursor_post_blend = false;
            let primary_offloads = next_frame_state
                .plane_state(self.surface.plane())
                .and_then(|state| state.config.as_ref())
                .and_then(|config| config.color_pipeline.as_ref())
                .and_then(|pipeline| pipeline.post_blend())
                == Some(true);
            let cursor_plane = self
                .planes
                .cursor
                .iter()
                .map(|info| info.handle)
                .find(|handle| next_frame_state.is_assigned(*handle));
            if let (false, Some(handle), Some(element)) =
                (primary_offloads, cursor_plane, cursor_plane_element)
            {
                trace!("primary plane did not offload the encode, re-filling the cursor plane");
                let state = next_frame_state.plane_state_mut(handle).unwrap();
                let z_index = state.element_state.take().map(|s| s.z_index).unwrap_or_default();
                state.config = None;
                state.skip = false;
                state.needs_test = false;

                let reassigned = self.try_assign_cursor_plane(
                    renderer,
                    element,
                    z_index,
                    element.geometry(output_scale),
                    output_scale,
                    &mut next_frame_state,
                    output_transform,
                    output_geometry,
                    frame_flags,
                    presentation_mode,
                );
                if reassigned.is_none() {
                    // The primary plane isn't scanning anything out (that is what the offload
                    // was for), so the cursor can be composited into its buffer.
                    cursor_plane_element = None;
                    render_element_states.states.remove(element.id());
                    primary_plane_elements.insert(0, element);
                }
            }
        }

        // Re-borrow, re-filling the cursor plane above needed `self` mutably.
        let previous_state = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame);

        let render = next_frame_state
            .plane_buffer(self.surface.plane())
            .map(|config| matches!(config.buffer, ScanoutBuffer::Swapchain(_)))
            .unwrap_or(false);

        if render {
            trace!(
                "rendering {} elements on the primary {:?}",
                primary_plane_elements.len(),
                self.surface.plane(),
            );
            let (mut dmabuf, age) = {
                let primary_plane_state = next_frame_state.plane_state(self.surface.plane()).unwrap();
                let config = primary_plane_state.config.as_ref().unwrap();
                let slot = match &config.buffer.buffer {
                    ScanoutBuffer::Swapchain(slot) => slot,
                    _ => unreachable!(),
                };

                // It is safe to call export multiple times as the Slot will cache the dmabuf for us
                let dmabuf = slot.export().map_err(FrameError::AsDmabufError)?;
                let age = slot.age().into();
                (dmabuf, age)
            };

            // store the current renderer debug flags and replace them
            // with our own
            let renderer_debug_flags = renderer.debug_flags();
            renderer.set_debug_flags(self.debug_flags);

            // First we collect all our fake elements for overlay and underlays
            // This is used to transport the opaque regions for elements that
            // have been assigned to planes and to realize hole punching for
            // underlays. We use an Id per plane/element combination to not
            // interfere with the element damage state in the output damage tracker.
            // Using the original element id would store the commit in the
            // OutputDamageTracker without actual rendering anything -> bad
            // Using a id per plane could result in an issue when a different
            // element with the same geometry gets assigned and has the same
            // commit -> unlikely but possible
            // So we use an Id per plane for as long as we have the same element
            // on that plane.
            let overlay_plane_elements = overlay_plane_elements.iter().filter_map(|(p, element)| {
                let id = self
                    .overlay_plane_element_ids
                    .plane_id_for_element_id(p, element.id());

                let plane_z_pos = self
                    .planes
                    .overlay
                    .iter()
                    .find_map(|info| {
                        if info.handle == *p {
                            Some(info.zpos.unwrap_or_default())
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default();
                let is_underlay = plane_z_pos < self.surface.plane_info().zpos.unwrap_or_default();
                if is_underlay {
                    Some(HolepunchRenderElement::from_render_element(id, element, output_scale).into())
                } else {
                    OverlayPlaneElement::from_render_element(id, *element, output_scale)
                        .map(DrmRenderElements::from)
                }
            });
            // Then render all remaining elements assigned to the primary plane
            let elements = overlay_plane_elements
                .chain(
                    primary_plane_elements
                        .into_iter()
                        .map(|e| DrmRenderElements::Other(e)),
                )
                .collect::<Vec<_>>();

            let mut framebuffer = renderer
                .bind(&mut dmabuf)
                .map_err(|err| RenderFrameError::RenderFrame(OutputDamageTrackerError::Rendering(err)))?;
            let render_res = compose(
                &mut self.damage_tracker,
                renderer,
                &mut framebuffer,
                age,
                &elements,
                clear_color,
            );

            // restore the renderer debug flags
            renderer.set_debug_flags(renderer_debug_flags);

            match render_res {
                Ok(render_output_result) => {
                    if render_output_result.damage.is_none() {
                        // if we receive no damage we can assume no rendering took place
                        // and we should trigger a cleanup of the renderer texture cache
                        // to prevent holding textures longer then necessary
                        let _ = renderer.cleanup_texture_cache();
                    }

                    for (id, state) in render_output_result.states.states.into_iter() {
                        // Skip the state for our fake elements
                        if self.overlay_plane_element_ids.contains_plane_id(&id) {
                            continue;
                        }

                        if let Some(existing_state) = render_element_states.states.get_mut(&id) {
                            if matches!(
                                existing_state.presentation_state,
                                RenderElementPresentationState::Skipped
                            ) {
                                *existing_state = state;
                            } else {
                                existing_state.visible_area += state.visible_area;
                            }
                        } else {
                            render_element_states.states.insert(id.clone(), state);
                        }
                    }

                    // Fixup damage on plane, if we used the plane for direct scan-out before
                    // but now use it for rendering we do not replace the damage which is
                    // the whole plane initially.
                    let had_direct_scan_out = previous_state
                        .plane_state(self.surface.plane())
                        .map(|state| state.element_state.is_some())
                        .unwrap_or(true);

                    let primary_plane_state = next_frame_state.plane_state_mut(self.surface.plane()).unwrap();
                    let config = primary_plane_state.config.as_mut().unwrap();

                    if !had_direct_scan_out {
                        if let Some(render_damage) = render_output_result.damage {
                            trace!("rendering damage: {:?}", render_damage);

                            self.primary_plane_damage_bag.add(render_damage.iter().map(|d| {
                                d.to_logical(1).to_buffer(
                                    1,
                                    Transform::Normal,
                                    &output_geometry.size.to_logical(1),
                                )
                            }));

                            // Here we need to apply the output_transform to the damage since we
                            // haven't rotated our framebuffer. dst is already in the same
                            // coordinate space src is, so no transform needed.
                            config.damage_clips = cached_damage_clips(
                                &self.surface,
                                &self.plane_damage_cache,
                                self.surface.plane(),
                                config.properties.src,
                                config.properties.dst,
                                Transform::Normal,
                                output_transform,
                                render_damage.iter().copied(),
                            )
                            .ok()
                            .flatten();
                            config.sync = Some((render_output_result.sync.clone(), None));
                        } else {
                            trace!("skipping primary plane, no damage");

                            primary_plane_state.skip = true;
                            *config = previous_state
                                .plane_state(self.surface.plane())
                                .and_then(|state| state.config.as_ref().cloned())
                                .unwrap_or_else(|| config.clone());
                        }
                    } else {
                        trace!(
                            "clearing previous direct scan-out on primary plane, damaging complete output"
                        );
                        self.primary_plane_damage_bag
                            .add([output_geometry.to_logical(1).to_buffer(
                                1,
                                Transform::Normal,
                                &output_geometry.size.to_logical(1),
                            )]);

                        config.sync = Some((render_output_result.sync.clone(), None));
                    }
                }
                Err(err) => {
                    // Rendering failed at some point, reset the buffers
                    // as we probably now have some half drawn buffer
                    self.reset_primary_buffers();
                    return Err(RenderFrameError::from(err));
                }
            }
        } else {
            // if we are constantly doing direct scan-out on the primary plane
            // we have to cleanup the renderer texture cache as this would
            // only happen implicit during rendering otherwise
            let _ = renderer.cleanup_texture_cache();
        }

        let primary_plane_element = if render {
            let (slot, sync) = {
                let primary_plane_state = next_frame_state.plane_state(self.surface.plane()).unwrap();
                let config = primary_plane_state.config.as_ref().unwrap();
                (
                    config.buffer.clone(),
                    config
                        .sync
                        .as_ref()
                        .map(|(sync, _)| sync.clone())
                        .unwrap_or_default(),
                )
            };

            PrimaryPlaneElement::Swapchain(PrimarySwapchainElement {
                slot,
                transform: output_transform,
                damage: self.primary_plane_damage_bag.snapshot(),
                sync,
            })
        } else {
            PrimaryPlaneElement::Element(primary_plane_scanout_element.unwrap())
        };

        // if the update only contains a cursor position update, skip it for vrr
        if kind.can_skip_cursor_only_updates(frame_flags)
            && next_frame_state.planes.iter().all(|(plane, state)| {
                state.skip
                    || (self.planes.cursor.iter().any(|p| *plane == p.handle)
                        && state.buffer().map(|b| &b.fb)
                            == previous_state.plane_buffer(*plane).map(|b| &b.fb))
            })
        {
            for plane in self.planes.cursor.iter() {
                let Some(state) = next_frame_state.plane_state_mut(plane.handle) else {
                    continue;
                };
                state.skip = true;
            }
        }

        // In case we want to do an async page flip make sure
        // that we at least now that it won't fail.
        let presentation_mode = if presentation_mode == PresentationMode::Async
            && next_frame_state.is_fully_compatible(previous_state)
        {
            let async_page_flip_might_supported =
                next_frame_state.planes.iter().all(|(plane_handle, state)| {
                    let Some(buffer) = state.buffer() else {
                        return true;
                    };

                    let Some(plane_info) = self
                        .planes
                        .primary
                        .iter()
                        .find(|plane| plane.handle == *plane_handle)
                        .or_else(|| {
                            self.planes
                                .overlay
                                .iter()
                                .find(|plane| plane.handle == *plane_handle)
                        })
                    else {
                        return false;
                    };

                    let Some(async_formats) = plane_info.formats_async.as_ref() else {
                        return true;
                    };

                    async_formats.contains(&buffer.format())
                });

            if async_page_flip_might_supported {
                presentation_mode
            } else {
                PresentationMode::VSync
            }
        } else {
            PresentationMode::VSync
        };

        let next_frame = PreparedFrame {
            kind,
            frame: next_frame_state,
            presentation_mode,
        };
        let frame_reference: RenderFrameResult<'a, A::Buffer, F::Framebuffer, E> = RenderFrameResult {
            is_empty: next_frame.is_empty(),
            primary_element: primary_plane_element,
            overlay_elements: overlay_plane_elements.into_values().collect(),
            cursor_element: cursor_plane_element,
            states: render_element_states,
            primary_plane_element_id: self.primary_plane_element_id.clone(),
            supports_fencing: self.supports_fencing,
        };

        // We only store the next frame if it actually contains any changes or if a commit is pending
        // Storing the (empty) frame could keep a reference to wayland buffers which
        // could otherwise be potentially released on `frame_submitted`
        if !next_frame.is_empty() {
            self.next_frame = Some(next_frame);
        }

        Ok(frame_reference)
    }

    /// Queues the current frame for scan-out.
    ///
    /// If `render_frame` has not been called prior to this function or returned no damage
    /// this function will return [`FrameError::EmptyFrame`]. Instead of calling `queue_frame` it
    /// is the callers responsibility to re-schedule the frame. A simple strategy for frame
    /// re-scheduling is to queue a one-shot timer that will trigger after approximately one
    /// retrace duration.
    ///
    /// *Note*: It is your responsibility to synchronize rendering if the [`RenderFrameResult`]
    /// returned by the previous [`render_frame`](DrmCompositor::render_frame) call returns `true` on [`RenderFrameResult::needs_sync`].
    ///
    /// *Note*: This function needs to be followed up with [`DrmCompositor::frame_submitted`]
    /// when a vblank event is received, that denotes successful scan-out of the frame.
    /// Otherwise the underlying swapchain will eventually run out of buffers.
    ///
    /// `user_data` can be used to attach some data to a specific buffer and later retrieved with [`DrmCompositor::frame_submitted`]
    #[profiling::function]
    pub fn queue_frame(&mut self, user_data: U) -> FrameResult<(), A, F> {
        if !self.surface.is_active() {
            return Err(FrameErrorType::<A, F>::DrmError(DrmError::DeviceInactive));
        }

        let prepared_frame = self.next_frame.take().ok_or(FrameErrorType::<A, F>::EmptyFrame)?;
        if prepared_frame.is_empty() {
            return Err(FrameErrorType::<A, F>::EmptyFrame);
        }

        if let Some(slot) = prepared_frame.frame.rendered_primary(self.surface.plane()) {
            self.swapchain.submitted(slot);
        }

        self.queued_frame = Some(QueuedFrame {
            prepared_frame,
            user_data,
        });
        if self.pending_frame.is_none() {
            self.submit()?;
        }
        Ok(())
    }

    /// Takes all synchronization points from the frame prepared by the last
    /// [`render_frame`](DrmCompositor::render_frame) call.
    ///
    /// After calling this function, the next [`queue_frame`](DrmCompositor::queue_frame)
    /// will submit the prepared frame without any input fences. The caller must wait for every
    /// returned synchronization point before queueing the frame. This is useful for drivers where
    /// KMS input fences are unreliable, while still allowing the waits to be integrated into an
    /// asynchronous event loop.
    #[must_use = "all returned synchronization points must be awaited before queueing the frame"]
    pub fn take_pending_frame_sync_points(&mut self) -> Vec<SyncPoint> {
        let Some(frame) = self.next_frame.as_mut() else {
            return Vec::new();
        };

        frame
            .frame
            .planes
            .iter_mut()
            .filter_map(|(_, state)| {
                state
                    .config
                    .as_mut()
                    .and_then(|config| config.sync.take())
                    .map(|(sync, _)| sync)
            })
            .collect()
    }

    /// Commits the current frame for scan-out.
    ///
    /// If `render_frame` has not been called prior to this function or returned no damage
    /// this function will return [`FrameError::EmptyFrame`]. Instead of calling `commit_frame` it
    /// is the callers responsibility to re-schedule the frame. A simple strategy for frame
    /// re-scheduling is to queue a one-shot timer that will trigger after approximately one
    /// retrace duration.
    ///
    /// *Note*: It is your responsibility to synchronize rendering if the [`RenderFrameResult`]
    /// returned by the previous [`render_frame`](DrmCompositor::render_frame) call returns `true` on [`RenderFrameResult::needs_sync`].
    ///
    /// *Note*: This function should not be followed up with [`DrmCompositor::frame_submitted`]
    /// and will not generate a vblank event on the underlying device.
    pub fn commit_frame(&mut self) -> FrameResult<(), A, F> {
        if !self.surface.is_active() {
            return Err(FrameErrorType::<A, F>::DrmError(DrmError::DeviceInactive));
        }

        let mut prepared_frame = self.next_frame.take().ok_or(FrameErrorType::<A, F>::EmptyFrame)?;
        if prepared_frame.is_empty() {
            return Err(FrameErrorType::<A, F>::EmptyFrame);
        }

        if let Some(slot) = prepared_frame.frame.rendered_primary(self.surface.plane()) {
            self.swapchain.submitted(slot);
        }

        let flip = prepared_frame
            .frame
            .commit(&self.surface, self.supports_fencing, false)
            .map(|_| PresentationMode::VSync);

        let res = self.handle_flip(&mut prepared_frame, flip);

        if res.is_ok() {
            self.retain_previous_primary();
            self.queued_frame = None;
            self.pending_frame = None;
            self.current_frame = prepared_frame.frame;
            self.update_post_blend_draining();
        }

        res.map(|_| ())
    }

    /// Re-evaluates the current state of the crtc and forces calls to [`render_frame`](DrmCompositor::render_frame)
    /// to return `false` for [`RenderFrameResult::is_empty`] until a frame is queued with [`queue_frame`](DrmCompositor::queue_frame).
    ///
    /// It is recommended to call this function after this used [`Session`](crate::backend::session::Session)
    /// gets re-activated / VT switched to.
    ///
    /// If the CRTC has lost its mode and all connectors, the old page flip may never
    /// arrive. In this case old frames are discarded as in [`Self::clear`], without
    /// issuing a second modeset. Check [`Self::pending_frame`] before awaiting a flip.
    pub fn reset_state(&mut self) -> Result<(), DrmError> {
        self.plane_damage_cache.get_mut().clear();
        self.retained_framebuffers.entries.clear();
        self.forget_failed_planes();
        // Re-reading hardware state can fail partway through (for example after a VT switch).
        // In that case the old frame must still not authorize skipping the next plane test.
        self.reset_pending = true;
        self.current_frame.presentation_state = None;
        if let Some(pending) = &mut self.pending_frame {
            pending.frame.presentation_state = None;
        }
        let reset = self.surface.reset_state();
        // Rebuilding property blobs can fail after reading a disabled CRTC. On error
        // require a fresh kernel read before abandoning a pending flip. Never infer a
        // disable from a stale or partially updated software snapshot.
        let disabled = if reset.is_ok() {
            self.surface.current_mode().size() == (0, 0)
                && self.surface.current_connectors().into_iter().next().is_none()
        } else {
            self.pending_frame.is_some()
                && self.surface.is_active()
                && self
                    .surface
                    .get_crtc(self.surface.crtc())
                    .is_ok_and(|info| info.mode().is_none())
        };
        if disabled {
            self.previous_primary_slot = None;
            PreparedFrame::discard_after_disable(
                &mut self.current_frame,
                &mut self.pending_frame,
                &mut self.queued_frame,
                &mut self.next_frame,
            );
        }
        reset
    }

    #[profiling::function]
    fn submit(&mut self) -> FrameResult<PresentationMode, A, F> {
        let QueuedFrame {
            mut prepared_frame,
            user_data,
        } = self.queued_frame.take().unwrap();

        let allow_partial_update = prepared_frame.kind == PreparedFrameKind::Partial;
        let flip = if self.surface.commit_pending() {
            prepared_frame
                .frame
                .commit(&self.surface, self.supports_fencing, allow_partial_update)
                .map(|_| PresentationMode::VSync)
        } else {
            let previous_state = self
                .pending_frame
                .as_ref()
                .map(|f| &f.frame)
                .unwrap_or(&self.current_frame);

            let is_fully_compatible = prepared_frame.frame.is_fully_compatible(previous_state);

            // If the properties of the plane did not change we can expect the async flip state to
            // also stay unchanged. So in case it failed previously we can skip trying again.
            if is_fully_compatible {
                prepared_frame.frame.async_flip_failed = previous_state.async_flip_failed;
            }

            let mut flip_flags = PageFlipFlags::EVENT;

            // As already noted async page flips are only allowed when only the primary plane
            // changed in a compatible way. We also want to skip it in case we already tried
            // and failed. An async page flip can for example also fail for certain modifiers,
            // for example on intel compressed formats might not be allowed.
            if prepared_frame.presentation_mode == PresentationMode::Async
                && is_fully_compatible
                && allow_partial_update
                && !prepared_frame.frame.async_flip_failed
            {
                flip_flags |= PageFlipFlags::ASYNC;
            }

            let flip = prepared_frame
                .frame
                .page_flip(
                    &self.surface,
                    self.supports_fencing,
                    allow_partial_update,
                    flip_flags,
                )
                .map(|_| {
                    if flip_flags.contains(PageFlipFlags::ASYNC) {
                        PresentationMode::Async
                    } else {
                        PresentationMode::VSync
                    }
                });

            // If an async page flip fails we retry without async and note
            // that it failed to not try again until the plane properties change.
            if flip.is_err() && flip_flags.contains(PageFlipFlags::ASYNC) {
                prepared_frame.frame.async_flip_failed = true;
                prepared_frame
                    .frame
                    .page_flip(
                        &self.surface,
                        self.supports_fencing,
                        allow_partial_update,
                        PageFlipFlags::EVENT,
                    )
                    .map(|_| PresentationMode::VSync)
            } else {
                flip
            }
        };

        let res = self.handle_flip(&mut prepared_frame, flip);

        if let Ok(presentation_mode) = res {
            self.pending_frame = Some(PendingFrame {
                frame: prepared_frame.frame,
                user_data,
                presentation_mode,
            });
        }

        res
    }

    fn handle_flip(
        &mut self,
        prepared_frame: &mut PreparedFrame<A, F>,
        flip: Result<PresentationMode, crate::backend::drm::error::Error>,
    ) -> FrameResult<PresentationMode, A, F> {
        prepared_frame
            .frame
            .finish_swapchain_flip(self.surface.plane(), &mut self.swapchain, &flip);
        match flip {
            Ok(mode) => prepared_frame.submitted(&mut self.reset_pending, mode, self.surface.vrr_enabled()),
            Err(crate::backend::drm::error::Error::Access(ref access))
                if access.source.kind() == ErrorKind::InvalidInput =>
            {
                // In case the commit/flip failed while we tried to directly scan-out
                // something on the primary plane we can try to mark this as failed for
                // the next call to render_frame
                let primary_plane_element_state = prepared_frame
                    .frame
                    .plane_state(self.surface.plane())
                    .and_then(|plane_state| {
                        plane_state
                            .element_state
                            .as_ref()
                            .map(|element_state| &element_state.id)
                    })
                    .and_then(|primary_plane_element_id| {
                        self.element_states.get_mut(primary_plane_element_id)
                    });

                if let Some(primary_plane_element_state) = primary_plane_element_state {
                    for instance in primary_plane_element_state.instances.iter_mut() {
                        instance.failed_planes.primary = Some(PrimaryPlaneFailure::Scanout);
                    }
                }
            }
            Err(_) => {}
        };

        flip.map_err(FrameError::DrmError)
    }

    /// Access the currently pending frame without submitting it
    pub fn pending_frame(&self) -> Option<FrameRef<'_, U>> {
        self.pending_frame.as_ref().map(|frame| FrameRef {
            user_data: &frame.user_data,
            presentation_mode: frame.presentation_mode,
        })
    }

    /// Access the currently queued frame
    pub fn queued_frame(&self) -> Option<FrameRef<'_, U>> {
        self.queued_frame.as_ref().map(|frame| FrameRef {
            user_data: &frame.user_data,
            presentation_mode: frame.prepared_frame.presentation_mode,
        })
    }

    /// Marks the current frame as submitted.
    ///
    /// *Note*: Needs to be called, after the vblank event of the matching [`DrmDevice`](super::DrmDevice)
    /// was received after calling [`DrmCompositor::queue_frame`] on this surface.
    /// Otherwise the underlying swapchain will run out of buffers eventually.
    pub fn frame_submitted(&mut self) -> FrameResult<U, A, F> {
        let (data, submission) = self.frame_submitted_with_result().ok_or(FrameError::EmptyFrame)?;
        submission.map(|()| data)
    }

    /// Complete the pending flip as in [`Self::frame_submitted`], keeping its user data
    /// even if submission of the next queued frame fails. Returns `None` if no flip was
    /// pending. The result is `Ok(())` if there was no queued frame or it was submitted.
    #[profiling::function]
    pub fn frame_submitted_with_result(&mut self) -> Option<(U, FrameResult<(), A, F>)> {
        let PendingFrame {
            mut frame, user_data, ..
        } = self.pending_frame.take()?;
        self.retain_previous_primary();
        std::mem::swap(&mut frame, &mut self.current_frame);
        self.update_post_blend_draining();
        let submission = if self.queued_frame.is_some() {
            self.submit().map(|_| ())
        } else {
            Ok(())
        };
        Some((user_data, submission))
    }

    fn retain_previous_primary(&mut self) {
        if !self.keep_previous_frame_buffer {
            return;
        }

        // A blocking commit can replace a frame whose flip event is still pending.
        let previous = self
            .pending_frame
            .as_ref()
            .map_or(&self.current_frame, |p| &p.frame);
        // A cursor-only flip can leave the primary marked as skipped but still on screen.
        self.previous_primary_slot =
            previous
                .plane_buffer(self.surface.plane())
                .and_then(|buffer| match &buffer.buffer {
                    ScanoutBuffer::Swapchain(slot) => Some(slot.clone()),
                    _ => None,
                });
    }

    /// Keep the previous primary swapchain buffer until the next completed flip.
    ///
    /// This works around drivers that report completion before scanout has finished reading
    /// the old buffer. It typically requires one extra buffer and more damage to redraw.
    /// Disabled by default. Direct scanout buffers are unaffected.
    pub fn set_keep_previous_frame_buffer(&mut self, keep: bool) {
        self.keep_previous_frame_buffer = keep;
        if !keep {
            self.previous_primary_slot = None;
        }
    }

    fn reset_primary_buffers(&mut self) {
        self.previous_primary_slot = None;
        self.swapchain.reset_buffers();
    }

    /// Reset the underlying buffers
    pub fn reset_buffers(&mut self) {
        self.reset_primary_buffers();
        if let Some(cursor_state) = self.cursor_state.as_mut() {
            cursor_state.buffer_cache.clear();
        }
    }

    /// Reset the age for all buffers.
    ///
    /// This can be used to efficiently clear the damage history without having to
    /// modify the damage for each surface.
    pub fn reset_buffer_ages(&mut self) {
        self.swapchain.reset_buffer_ages();
    }

    /// Returns the underlying [`crtc`] of this surface
    pub fn crtc(&self) -> crtc::Handle {
        self.surface.crtc()
    }

    /// Returns the underlying [`plane`] of this surface
    pub fn plane(&self) -> plane::Handle {
        self.surface.plane()
    }

    /// Currently used [`connector`]s of this `Surface`
    pub fn current_connectors(&self) -> impl IntoIterator<Item = connector::Handle> {
        self.surface.current_connectors()
    }

    /// Returns the pending [`connector`]s
    /// used for the next frame queued via [`queue_frame`](DrmCompositor::queue_frame).
    pub fn pending_connectors(&self) -> impl IntoIterator<Item = connector::Handle> {
        self.surface.pending_connectors()
    }

    /// Tries to add a new [`connector`]
    /// to be used after the next commit.
    ///
    /// **Warning**: You need to make sure, that the connector is not used with another surface
    /// or was properly removed via `remove_connector` + `commit` before adding it to another surface.
    /// Behavior if failing to do so is undefined, but might result in rendering errors or the connector
    /// getting removed from the other surface without updating it's internal state.
    ///
    /// Fails if the `connector` is not compatible with the underlying [`crtc`]
    /// (e.g. no suitable [`encoder`](drm::control::encoder) may be found)
    /// or is not compatible with the currently pending
    /// [`Mode`].
    pub fn add_connector(&self, connector: connector::Handle) -> FrameResult<(), A, F> {
        self.surface
            .add_connector(connector)
            .map_err(FrameError::DrmError)
    }

    /// Tries to mark a [`connector`]
    /// for removal on the next commit.
    pub fn remove_connector(&self, connector: connector::Handle) -> FrameResult<(), A, F> {
        self.surface
            .remove_connector(connector)
            .map_err(FrameError::DrmError)
    }

    /// Tries to replace the current connector set with the newly provided one on the next commit.
    ///
    /// Fails if one new `connector` is not compatible with the underlying [`crtc`]
    /// (e.g. no suitable [`encoder`](drm::control::encoder) may be found)
    /// or is not compatible with the currently pending
    /// [`Mode`].
    pub fn set_connectors(&self, connectors: &[connector::Handle]) -> FrameResult<(), A, F> {
        self.surface
            .set_connectors(connectors)
            .map_err(FrameError::DrmError)
    }

    /// Returns the currently active [`Mode`]
    /// of the underlying [`crtc`]
    pub fn current_mode(&self) -> Mode {
        self.surface.current_mode()
    }

    /// Returns the currently pending [`Mode`]
    /// to be used after the next commit.
    pub fn pending_mode(&self) -> Mode {
        self.surface.pending_mode()
    }

    /// Tries to set a new [`Mode`]
    /// to be used after the next commit.
    ///
    /// Fails if the mode is not compatible with the underlying
    /// [`crtc`] or any of the
    /// pending [`connector`]s.
    pub fn use_mode(&mut self, mode: Mode) -> FrameResult<(), A, F> {
        self.surface.use_mode(mode).map_err(FrameError::DrmError)?;
        let (w, h) = mode.size();
        self.swapchain.resize(w as _, h as _);
        Ok(())
    }

    /// Returns if Variable Refresh Rate is advertised as supported by the given connector.
    ///
    /// See [`DrmSurface::vrr_supported`] for more details.
    pub fn vrr_supported(&self, conn: connector::Handle) -> FrameResult<VrrSupport, A, F> {
        self.surface.vrr_supported(conn).map_err(FrameError::DrmError)
    }

    /// Returns if Variable Refresh Rate is currently enabled for frames composed by this [`DrmCompositor`].
    pub fn vrr_enabled(&self) -> bool {
        self.surface.vrr_enabled()
    }

    /// Tries to set variable refresh rate (VRR) for the next frame.
    ///
    /// After a change, schedule a redraw even on an idle output. The compositor will
    /// return a non-empty frame until a full update succeeds, even without damage.
    /// The update may require a modeset. See [`Self::vrr_supported`].
    pub fn use_vrr(&mut self, vrr: bool) -> FrameResult<(), A, F> {
        let previous = self.surface.vrr_enabled();
        let staged = self.surface.use_vrr(vrr).map(|()| self.surface.vrr_enabled());
        let changed = PreparedFrame::stage_vrr_update(
            previous,
            staged,
            &mut self.reset_pending,
            &mut self.queued_frame,
            &mut self.next_frame,
        )
        .map_err(FrameError::DrmError)?;
        if changed {
            self.forget_failed_planes();
        }
        Ok(())
    }

    /// Returns the colorspaces supported by the given connector's `Colorspace` property.
    ///
    /// See [`DrmSurface::supported_colorspaces`] for more details.
    pub fn supported_colorspaces(&self, conn: connector::Handle) -> FrameResult<Vec<Colorspace>, A, F> {
        self.surface
            .supported_colorspaces(conn)
            .map_err(FrameError::DrmError)
    }

    /// Returns whether the given connector supports the `HDR_OUTPUT_METADATA` property.
    ///
    /// See [`DrmSurface::hdr_metadata_supported`] for more details.
    pub fn hdr_metadata_supported(&self, conn: connector::Handle) -> FrameResult<bool, A, F> {
        self.surface
            .hdr_metadata_supported(conn)
            .map_err(FrameError::DrmError)
    }

    /// Returns whether the connector exposes NVIDIA's `NV_HDMI_VSIF_METADATA` property.
    ///
    /// See [`DrmSurface::hdmi_vsif_supported`] for more details.
    pub fn hdmi_vsif_supported(&self, conn: connector::Handle) -> FrameResult<bool, A, F> {
        self.surface
            .hdmi_vsif_supported(conn)
            .map_err(FrameError::DrmError)
    }

    /// Returns the color pipelines advertised on the given plane.
    ///
    /// See [`DrmSurface::plane_color_pipelines`] for more details.
    pub fn plane_color_pipelines(&self, plane: plane::Handle) -> FrameResult<Vec<ColorPipeline>, A, F> {
        self.surface
            .plane_color_pipelines(plane)
            .map_err(FrameError::DrmError)
    }

    /// Sets the per-element color transforms used for direct scan-out on subsequent frames.
    ///
    /// An element listed here is only assigned to a plane whose color pipeline can express its
    /// transform; the pipeline is programmed as part of the same atomic commit that scans the
    /// element out. Elements whose transform no plane can express are rendered instead, where
    /// the renderer is responsible for the equivalent color conversion. Listing an element
    /// with `Some(ScanoutColorTransform::IDENTITY)` marks it as matching the output's signal
    /// (scan-out with the pipeline bypassed). Listing an element with `None` excludes it from
    /// direct scan-out entirely: its conversion cannot be expressed by a plane color pipeline
    /// at all (e.g. it requires tone mapping), so it must always go through the renderer.
    ///
    /// `deny_unlisted` controls elements *not* in the map: `false` scans them out unconverted,
    /// `true` excludes them from direct scan-out entirely. Set it on outputs whose signal
    /// differs from the natural encoding of elements (e.g. an HDR output compositing SDR
    /// content), so that elements without a known transform can never reach a plane raw.
    ///
    /// The state persists across frames; call with an empty map and `false` to restore the
    /// default behavior.
    #[allow(clippy::mutable_key_type)] // Id's Eq/Hash are stable.
    pub fn use_color_transforms(
        &mut self,
        transforms: HashMap<Id, Option<ScanoutColorTransform>>,
        deny_unlisted: bool,
    ) {
        if self.element_color_transforms == transforms && self.deny_untransformed_scanout == deny_unlisted {
            return;
        }
        self.element_color_transforms = transforms;
        self.deny_untransformed_scanout = deny_unlisted;
        self.forget_failed_planes();
    }

    /// Sets a post-processing transform for cursor plane contents.
    ///
    /// Cursor plane contents bypass the renderer entirely (they are copied or
    /// software-rendered into the cursor buffer), so on outputs whose signal differs from
    /// plain sRGB the cursor pixels must be converted on the CPU; the transform runs over the
    /// premultiplied ARGB8888 buffer every time the cursor is (re-)drawn. `None` restores the
    /// pass-through behavior.
    ///
    /// Setting a transform always re-renders the cursor plane on the next frame, so only call
    /// this when the transform actually changes.
    pub fn set_cursor_buffer_transform(&mut self, transform: Option<CursorBufferTransformFn>) {
        self.cursor_buffer_transform = transform.map(CursorBufferTransform);
        self.cursor_buffer_transform_dirty = true;
        if let Some(cursor_state) = self.cursor_state.as_mut() {
            cursor_state.buffer_cache.clear_mode(false);
        }
    }

    /// Sets the transform for cursor plane contents on frames that offload the encode behind
    /// blending (see [`use_post_blend_encode`](Self::use_post_blend_encode)).
    ///
    /// The CRTC gamma LUT applies to the cursor plane too, so on those frames the cursor must
    /// be converted to the same normalized linear light as the scanned out element instead of
    /// the output's signal. Without this transform the offload is only used while no cursor
    /// is on the cursor plane.
    ///
    /// Buffers filled with either transform are cached separately, so frames switching
    /// between the offload and regular scanout reuse them. Only call this when the transform
    /// actually changes.
    pub fn set_cursor_buffer_transform_post_blend(&mut self, transform: Option<CursorBufferTransformFn>) {
        self.cursor_buffer_transform_post_blend = transform.map(CursorBufferTransform);
        self.cursor_buffer_transform_dirty = true;
        if let Some(cursor_state) = self.cursor_state.as_mut() {
            cursor_state.buffer_cache.clear_mode(true);
        }
    }

    /// The pipeline configuration required to scan out the given element on the given plane:
    /// `Ok(None)` scans out with the pipeline bypassed, `Ok(Some(_))` programs the resolved
    /// pipeline, `Err(())` means the element must not be scanned out on this plane.
    fn scanout_color_pipeline(
        &self,
        element_id: &Id,
        plane: plane::Handle,
        format: DrmFourcc,
    ) -> Result<Option<Arc<ResolvedColorPipeline>>, ()> {
        let transform = match self.element_color_transforms.get(element_id) {
            // Listed with no expressible transform: the element must always be composited.
            Some(None) => return Err(()),
            Some(Some(transform)) => *transform,
            None if self.deny_untransformed_scanout => return Err(()),
            None => return Ok(None),
        };
        if transform.is_identity() {
            return Ok(None);
        }
        self.resolve_color_transform(plane, format, transform)
            .map(Some)
            .ok_or(())
    }

    /// Resolves a non-identity transform against the pipelines of `plane` for framebuffers of
    /// `format`, caching the result.
    fn resolve_color_transform(
        &self,
        plane: plane::Handle,
        format: DrmFourcc,
        transform: ScanoutColorTransform,
    ) -> Option<Arc<ResolvedColorPipeline>> {
        let mut cache = self.resolved_color_pipelines.borrow_mut();
        if let Some((_, _, _, resolved)) = cache.iter().find(|(handle, cached_format, cached, _)| {
            *handle == plane && *cached_format == format && *cached == transform
        }) {
            return resolved.clone();
        }

        let resolved = self
            .plane_color_pipelines
            .get(&plane)
            .into_iter()
            .flatten()
            .find_map(|pipeline| transform.resolve(self.surface.device_fd(), pipeline, format))
            .map(Arc::new);
        if resolved.is_none() {
            let pipelines = self.plane_color_pipelines.get(&plane).map_or(0, Vec::len);
            debug!(
                ?plane,
                pipelines,
                ?format,
                ?transform,
                "no color pipeline can express the scanout transform, denying scan-out"
            );
        }
        if cache.len() >= RESOLVED_COLOR_PIPELINE_CACHE_SIZE {
            cache.remove(0);
        }
        cache.push((plane, format, transform, resolved.clone()));
        resolved
    }

    /// Enables moving the encode of a single scanned out element behind blending, onto the
    /// CRTC's `GAMMA_LUT`, see [`PostBlendEncode`].
    ///
    /// This is for plane color pipelines that always end in linear light (nvidia's), which
    /// cannot express a transform with an encode stage. When an element listed in
    /// [`use_color_transforms`](Self::use_color_transforms) can't be scanned out on the
    /// primary plane with its transform, and nothing else is on any other plane, it is
    /// scanned out with its entry in `transforms` instead: the same conversion without the
    /// encode, and normalized to [`PostBlendEncode::linear_max`]. The gamma LUT is set in the
    /// same atomic commit.
    ///
    /// While enabled (and after disabling, until a frame without the offload has been
    /// committed), the compositor owns the CRTC gamma LUT: every primary plane commit resets it
    /// unless it carries the offload, so it must not be changed by other means. Check
    /// [`post_blend_encode_owns_gamma`](Self::post_blend_encode_owns_gamma) before doing so.
    ///
    /// Returns whether the offload is enabled; it is not supported without a `GAMMA_LUT`, or
    /// without color pipelines on the primary plane.
    #[allow(clippy::mutable_key_type)] // Id's Eq/Hash are stable.
    pub fn use_post_blend_encode(
        &mut self,
        encode: Option<PostBlendEncode>,
        transforms: HashMap<Id, ScanoutColorTransform>,
    ) -> bool {
        let Some(encode) = encode else {
            if self.post_blend.take().is_some() {
                self.post_blend_draining = true;
                self.forget_failed_planes();
            }
            return false;
        };

        if let Some(state) = self.post_blend.as_mut() {
            if state.encode == encode {
                if state.transforms != transforms {
                    state.transforms = transforms;
                    self.forget_failed_planes();
                }
                return true;
            }
        }

        if !self.plane_color_pipelines.contains_key(&self.surface.plane()) {
            return false;
        }
        if self.gamma_lut_prop.is_none() {
            self.gamma_lut_prop = self.query_gamma_lut_prop();
        }
        let Some((gamma_lut_prop, size)) = self.gamma_lut_prop else {
            return false;
        };
        let Some(lut) = encode.create_gamma_lut(self.surface.device_fd(), size) else {
            warn!("failed to create the post-blend encode gamma LUT");
            return false;
        };
        if self.post_blend_reset.is_none() {
            self.post_blend_reset = Some(Arc::new(ResolvedColorPipeline::with_gamma_lut(
                None,
                self.surface.crtc().into(),
                gamma_lut_prop,
                None,
            )));
        }

        self.post_blend = Some(PostBlendState {
            encode,
            transforms,
            lut,
        });
        self.post_blend_draining = false;
        self.forget_failed_planes();
        true
    }

    /// Whether the compositor currently owns the CRTC gamma LUT because of the post-blend
    /// encode offload (enabled, or disabled but not drained yet).
    pub fn post_blend_encode_owns_gamma(&self) -> bool {
        self.post_blend.is_some() || self.post_blend_draining
    }

    fn query_gamma_lut_prop(&self) -> Option<(property::Handle, u32)> {
        let crtc = self.surface.crtc();
        let props = self.surface.get_properties(crtc).ok()?;
        let (handles, values) = props.as_props_and_values();
        let mut lut = None;
        let mut size = None;
        for (handle, value) in handles.iter().zip(values) {
            let Ok(info) = self.surface.get_property(*handle) else {
                continue;
            };
            match info.name().to_str() {
                Ok("GAMMA_LUT") => lut = Some(*handle),
                Ok("GAMMA_LUT_SIZE") => size = u32::try_from(*value).ok(),
                _ => {}
            }
        }
        Some((lut?, size?))
    }

    /// Cached failures bypass plane tests even on a full update. Invalidate them when
    /// the output state or color transforms change independently of plane properties.
    fn forget_failed_planes(&mut self) {
        ElementState::forget_failed_planes(&mut self.element_states, &mut self.previous_element_states);
    }

    /// Adds the CRTC gamma LUT reset to a primary plane pipeline while the compositor owns the
    /// gamma LUT.
    fn with_post_blend_reset(
        &self,
        pipeline: Option<Arc<ResolvedColorPipeline>>,
    ) -> Option<Arc<ResolvedColorPipeline>> {
        if !self.post_blend_encode_owns_gamma() {
            return pipeline;
        }
        let (Some((gamma_lut_prop, _)), Some(reset)) = (self.gamma_lut_prop, &self.post_blend_reset) else {
            return pipeline;
        };
        match pipeline {
            None => Some(reset.clone()),
            Some(pipeline) => Some(self.gamma_pipeline_cache.borrow_mut().resolve(
                Some(&pipeline),
                self.surface.crtc().into(),
                gamma_lut_prop,
                None,
            )),
        }
    }

    /// The primary plane pipeline scanning out `element_id` with its encode offloaded behind
    /// blending, if the offload applies to this element and frame.
    fn post_blend_offload_pipeline(
        &self,
        element_id: &Id,
        format: DrmFourcc,
        frame_state: &CompositorFrameState<A, F>,
    ) -> Option<Arc<ResolvedColorPipeline>> {
        let state = self.post_blend.as_ref()?;
        let (gamma_lut_prop, _) = self.gamma_lut_prop?;
        let primary = self.surface.plane();
        // The gamma LUT applies to the whole output, so nothing else may be visible, except a
        // cursor that was filled for the offload.
        if frame_state.planes.iter().any(|(handle, plane_state)| {
            let post_blend_cursor = self.planes.cursor.iter().any(|info| info.handle == *handle)
                && plane_state
                    .element_state
                    .as_ref()
                    .is_some_and(|state| state.cursor_post_blend);
            *handle != primary && plane_state.config.is_some() && !post_blend_cursor
        }) {
            return None;
        }
        let transform = *state.transforms.get(element_id)?;
        let base = if transform.is_identity() {
            None
        } else {
            Some(self.resolve_color_transform(primary, format, transform)?)
        };
        Some(self.gamma_pipeline_cache.borrow_mut().resolve(
            base.as_ref(),
            self.surface.crtc().into(),
            gamma_lut_prop,
            Some(&state.lut),
        ))
    }

    /// Ends draining once a frame resetting the gamma LUT has been committed.
    fn update_post_blend_draining(&mut self) {
        if !self.post_blend_draining || self.post_blend.is_some() {
            return;
        }
        let reset = self
            .current_frame
            .plane_state(self.surface.plane())
            .and_then(|state| state.config.as_ref())
            .and_then(|config| config.color_pipeline.as_ref())
            .and_then(|pipeline| pipeline.post_blend())
            == Some(false);
        if reset {
            self.post_blend_draining = false;
        }
    }

    /// Returns the valid range of the given connector's `max bpc` property, if any.
    ///
    /// See [`DrmSurface::max_bpc_range`] for more details.
    pub fn max_bpc_range(&self, conn: connector::Handle) -> FrameResult<Option<RangeInclusive<u32>>, A, F> {
        self.surface.max_bpc_range(conn).map_err(FrameError::DrmError)
    }

    /// Returns the [`ConnectorColorState`] to be used after the next commit.
    pub fn pending_color_state(&self) -> ConnectorColorState {
        self.surface.pending_color_state()
    }

    /// Returns the currently active [`ConnectorColorState`].
    pub fn current_color_state(&self) -> ConnectorColorState {
        self.surface.current_color_state()
    }

    /// Stages a new [`ConnectorColorState`] (colorspace, HDR metadata, HDMI VSIF, max bpc) to be applied
    /// with the next queued frame.
    ///
    /// A changed color state upgrades the next frame submission to a full atomic modeset
    /// commit, so the connector color properties are applied in a *single* atomic commit
    /// together with the mode, CRTC and plane state.
    ///
    /// Tests the state with an unused swapchain framebuffer in this compositor's actual
    /// format and modifier, resetting other owned planes for the test. The buffer is neither
    /// rendered into nor submitted, and buffers still in flight are never acquired.
    ///
    /// See [`DrmSurface::use_color_state_with_planes`] for more details.
    pub fn use_color_state(&mut self, state: ConnectorColorState) -> FrameResult<(), A, F> {
        if !self.surface.is_active() {
            return Err(FrameError::DrmError(DrmError::DeviceInactive));
        }
        if self.surface.is_legacy() {
            return self.surface.use_color_state(state).map_err(FrameError::DrmError);
        }
        if self.surface.pending_color_state() == state {
            return Ok(());
        }
        let mode = self.surface.pending_mode();
        let size = Size::from((i32::from(mode.size().0), i32::from(mode.size().1)));
        let primary = self.acquire_primary_plane_state(size)?;
        let format = primary.config.as_ref().unwrap().properties.format;
        let mut test_frame = FrameState::from_planes(self.surface.plane(), &self.planes);
        test_frame.set_state(self.surface.plane(), primary);
        let planes = test_frame
            .build_planes(&self.surface, self.supports_fencing, false)
            .into_iter()
            .collect::<Vec<_>>();
        self.surface
            .use_color_state_with_planes(state, &planes)
            .map_err(|err| {
                warn!(
                    ?state,
                    ?format,
                    ?err,
                    "Connector color test failed with composition framebuffer"
                );
                FrameError::DrmError(err)
            })
    }

    /// Set the [`DebugFlags`] to use
    ///
    /// Note: This will reset the primary plane swapchain if
    /// the flags differ from the current flags
    pub fn set_debug_flags(&mut self, flags: DebugFlags) {
        if self.debug_flags != flags {
            self.debug_flags = flags;
            self.reset_primary_buffers();
        }
    }

    /// Returns the current enabled [`DebugFlags`]
    pub fn debug_flags(&self) -> DebugFlags {
        self.debug_flags
    }

    /// Returns a reference to the underlying drm surface
    pub fn surface(&self) -> &DrmSurface {
        &self.surface
    }

    /// Get the format of the underlying swapchain
    pub fn format(&self) -> DrmFourcc {
        self.swapchain.format()
    }

    /// Get the allowed modifiers of the underlying swapchain
    pub fn modifiers(&self) -> &[DrmModifier] {
        self.swapchain.modifiers()
    }

    /// Reset the underlying swapchain and assign a new color format.
    pub fn set_format(
        &mut self,
        allocator: A,
        code: DrmFourcc,
        modifiers: impl IntoIterator<Item = DrmModifier>,
    ) -> Result<(), FrameErrorType<A, F>> {
        let (swapchain, is_oapque) = Self::test_format(
            &self.surface,
            self.supports_fencing,
            &self.planes,
            allocator,
            &self.framebuffer_exporter,
            code,
            modifiers,
        )
        .map_err(|(_, err)| err)?;

        self.previous_primary_slot = None;
        self.swapchain = swapchain;
        self.primary_is_opaque = is_oapque;

        Ok(())
    }

    /// Change the output mode source.
    pub fn set_output_mode_source(&mut self, output_mode_source: OutputModeSource) {
        // Avoid clearing damage if mode source did not change.
        if output_mode_source == self.output_mode_source {
            return;
        }

        self.damage_tracker = OutputDamageTracker::from_mode_source(output_mode_source.clone());
        self.output_mode_source = output_mode_source;
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "trace", skip_all)]
    #[profiling::function]
    fn try_assign_element<'a, R, E>(
        &mut self,
        renderer: &mut R,
        element: &'a E,
        element_zindex: usize,
        element_geometry: Rectangle<i32, Physical>,
        element_is_opaque: bool,
        element_states: &mut IndexMap<Id, ElementState<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>,
        primary_plane_elements: &[&'a E],
        scale: Scale<f64>,
        frame_state: &mut CompositorFrameState<A, F>,
        output_transform: Transform,
        output_geometry: Rectangle<i32, Physical>,
        try_assign_primary_plane: bool,
        frame_flags: FrameFlags,
        presentation_mode: PresentationMode,
    ) -> Result<PlaneAssignment, Option<RenderingReason>>
    where
        R: Renderer + Bind<Dmabuf>,
        E: RenderElement<R>,
    {
        // Check if we have a free plane, otherwise we can exit early
        if !frame_flags.intersects(FrameFlags::ALLOW_SCANOUT) {
            trace!(
                "skipping direct scan-out for element {:?}, no free planes",
                element.id()
            );
            return Err(None);
        };
        if element.is_framebuffer_effect() {
            return Err(None);
        }

        let mut rendering_reason: Option<RenderingReason> = None;

        if try_assign_primary_plane {
            match self.try_assign_primary_plane(
                renderer,
                element,
                element_zindex,
                element_geometry,
                element_states,
                scale,
                frame_state,
                output_transform,
                output_geometry,
                frame_flags,
                presentation_mode,
            ) {
                Ok(plane) => {
                    trace!(
                        "assigned element {:?} to primary {:?}",
                        element.id(),
                        self.surface.plane()
                    );
                    return Ok(plane);
                }
                Err(err) => rendering_reason = rendering_reason.or(err),
            };
        }

        if let Some(plane) = self.try_assign_cursor_plane(
            renderer,
            element,
            element_zindex,
            element_geometry,
            scale,
            frame_state,
            output_transform,
            output_geometry,
            frame_flags,
            presentation_mode,
        ) {
            trace!("assigned element {:?} to cursor {:?}", element.id(), plane.handle);
            return Ok(plane);
        }

        match self.try_assign_overlay_plane(
            renderer,
            element,
            element_zindex,
            element_geometry,
            element_is_opaque,
            element_states,
            primary_plane_elements,
            scale,
            frame_state,
            output_transform,
            output_geometry,
            frame_flags,
            presentation_mode,
        ) {
            Ok(plane) => {
                trace!(
                    "assigned element {:?} to overlay plane {:?}",
                    element.id(),
                    plane.handle
                );
                return Ok(plane);
            }
            Err(err) => rendering_reason = rendering_reason.or(err),
        }

        Err(rendering_reason)
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "trace", skip_all)]
    #[profiling::function]
    fn try_assign_primary_plane<'a, R, E>(
        &mut self,
        renderer: &mut R,
        element: &'a E,
        element_zindex: usize,
        element_geometry: Rectangle<i32, Physical>,
        element_states: &mut IndexMap<Id, ElementState<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>,
        scale: Scale<f64>,
        frame_state: &mut CompositorFrameState<A, F>,
        output_transform: Transform,
        output_geometry: Rectangle<i32, Physical>,
        frame_flags: FrameFlags,
        presentation_mode: PresentationMode,
    ) -> Result<PlaneAssignment, Option<RenderingReason>>
    where
        R: Renderer,
        E: RenderElement<R>,
    {
        if !frame_flags
            .intersects(FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT | FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT_ANY)
        {
            return Err(None);
        }

        if frame_state
            .plane_state(self.surface.plane())
            .map(|state| state.element_state.is_some())
            .unwrap_or(true)
        {
            return Err(None);
        }

        let element_config = self.element_config(
            renderer,
            element,
            element_zindex,
            element_geometry,
            element_states,
            frame_state,
            output_transform,
            output_geometry,
            true,
        )?;

        if let ScanoutBuffer::Swapchain(slot) = &frame_state
            .plane_buffer(self.surface.plane())
            .expect("We have a buffer for the primary plane")
            .buffer
        {
            if !frame_flags.contains(FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT_ANY)
                && slot.format() != element_config.properties.format
            {
                trace!(
                    "failed to assign element {:?} to primary {:?}, format doesn't match",
                    element.id(),
                    self.surface.plane()
                );
                return Err(None);
            }
        }

        let has_underlay = self
            .planes
            .overlay
            .iter()
            .filter(|plane| {
                self.surface.plane_info().zpos.unwrap_or_default() > plane.zpos.unwrap_or_default()
            })
            .any(|plane| frame_state.is_assigned(plane.handle));

        if has_underlay {
            trace!(
                "failed to assign element {:?} to primary {:?}, already has underlay",
                element.id(),
                self.surface.plane()
            );
            return Err(None);
        }

        if let Some(failure) = element_config
            .failed_planes
            .primary
            .filter(|failure| failure.applies_to(presentation_mode))
        {
            // A cached rejection must retain its cause. In particular, unsupported color
            // transforms never reached an atomic test and must not become ScanoutFailed.
            return Err(failure.rendering_reason(presentation_mode));
        }

        let res = self.try_assign_plane(
            element,
            &element_config,
            self.surface.plane_info(),
            scale,
            frame_state,
            presentation_mode,
        );

        if let Err(reason) = &res {
            element_config.failed_planes.primary = Some((*reason).into());
        }

        res
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "trace", skip_all)]
    #[profiling::function]
    fn try_assign_cursor_plane<R, E>(
        &mut self,
        renderer: &mut R,
        element: &E,
        element_zindex: usize,
        element_geometry: Rectangle<i32, Physical>,
        scale: Scale<f64>,
        frame_state: &mut CompositorFrameState<A, F>,
        output_transform: Transform,
        output_geometry: Rectangle<i32, Physical>,
        frame_flags: FrameFlags,
        presentation_mode: PresentationMode,
    ) -> Option<PlaneAssignment>
    where
        R: Renderer,
        E: RenderElement<R>,
    {
        if !frame_flags.contains(FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT) {
            return None;
        }

        let Some(cursor_state) = self.cursor_state.as_mut() else {
            trace!("no cursor state, skipping cursor rendering");
            return None;
        };

        // only try to assign elements on a cursor plane that indicate so
        if element.kind() != Kind::Cursor {
            trace!(
                "skipping element {:?} on cursor plane(s), element kind not cursor",
                element.id(),
            );
            return None;
        }

        if presentation_mode == PresentationMode::Async {
            trace!(
                "skipping element {:?} on cursor plane(s), async presentation not supported",
                element.id(),
            );
            return None;
        }

        let element_size = output_transform.transform_size(element_geometry.size);

        // if the element is greater than the cursor size we can not
        // use the cursor plane to scan out the element
        if element_size.w > self.cursor_size.w || element_size.h > self.cursor_size.h {
            trace!("element {:?} too big for cursor plane(s), skipping", element.id(),);
            return None;
        }

        // For now we only support a single cursor plane, so first test if we already
        // assigned something to any cursor plane
        if let Some(plane_info) = self
            .planes
            .cursor
            .iter()
            .find(|plane_info| frame_state.is_assigned(plane_info.handle))
        {
            trace!(
                "skipping element {:?} on cursor {:?}, plane already has element assigned",
                element.id(),
                plane_info.handle
            );
            return None;
        }

        let previous_state = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame);

        // In case we have multiple cursor planes we will try to keep using
        // the same cursor plane for as long as possible.
        // So first we test the previous state for an assigned cursor plane and
        // if that fails we will try to pick the first unclaimed cursor plane.
        let Some((plane_info, plane_claim)) = self
            .planes
            .cursor
            .iter()
            .find_map(|plane_info: &PlaneInfo| {
                if previous_state.is_assigned(plane_info.handle) {
                    self.surface
                        .claim_plane(plane_info.handle)
                        .map(|claim| (plane_info, claim))
                } else {
                    None
                }
            })
            .or_else(|| {
                self.planes.cursor.iter().find_map(|plane_info| {
                    self.surface
                        .claim_plane(plane_info.handle)
                        .map(|claim| (plane_info, claim))
                })
            })
        else {
            trace!(
                "skipping element {:?} on cursor plane(s), no free plane found",
                element.id(),
            );
            return None;
        };

        let cursor_plane_size = if let Some(size_hints) = plane_info.size_hints.as_deref() {
            // size hints are in order of preference, so we can choose the first one
            // that can hold the whole element
            //
            // Note: we use the legacy cursor size as a pre-check and expect it to hold the
            // biggest possible size
            size_hints
                .iter()
                .find(|hint| hint.w as i32 >= element_size.w && hint.h as i32 >= element_size.h)
                .map(|hint| Size::<i32, Physical>::from((hint.w as i32, hint.h as i32)))
                .unwrap_or(self.cursor_size)
        } else {
            self.cursor_size
        };

        // this calculates the location of the cursor plane taking the simulated transform
        // into consideration
        let cursor_plane_location = output_transform
            .transform_point_in(element.location(scale), &output_geometry.size)
            - output_transform.transform_point_in(Point::default(), &cursor_plane_size);

        let previous_state = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame);

        let previous_element_state = previous_state
            .plane_state(plane_info.handle)
            .and_then(|state| state.element_state.as_ref());

        // if the output transform or scale change we have to (re-)render the cursor plane,
        // also if the element changed or reports damage we have to render it
        let render = self.cursor_buffer_transform_dirty
            || previous_element_state.is_some_and(|state| state.cursor_post_blend != self.cursor_post_blend)
            || cursor_state
                .previous_output_transform
                .map(|t| t != output_transform)
                .unwrap_or(true)
            || cursor_state
                .previous_output_scale
                .map(|s| s != scale)
                .unwrap_or(true)
            || previous_element_state
                .map(|element_state| {
                    element_state.id != *element.id()
                        || element.current_commit() != element_state.commit
                        || element_state.cursor_size != Some(element_size)
                })
                .unwrap_or(true)
            || previous_state
                .plane_state(plane_info.handle)
                .and_then(|state| {
                    state
                        .config
                        .as_ref()
                        .map(|config| config.properties.dst.size != cursor_plane_size)
                })
                .unwrap_or(true);

        // check if the cursor plane location changed
        let reposition = previous_state
            .plane_state(plane_info.handle)
            .and_then(|state| {
                state
                    .config
                    .as_ref()
                    .map(|config| config.properties.dst.loc != cursor_plane_location)
            })
            .unwrap_or(true);

        // ok, nothing changed, try to keep the previous state
        if !render && !reposition {
            let mut plane_state = previous_state.plane_state(plane_info.handle).unwrap().clone();
            plane_state.skip = true;
            // Note: we know that we had a cursor plane in the
            // previous frame and that nothing changed. In this
            // case skip the whole testing
            plane_state.needs_test = false;
            frame_state.set_state(plane_info.handle, plane_state);
            return Some(plane_info.into());
        }

        // we no not have to re-render but update the planes location
        if !render && reposition {
            trace!("repositioning cursor plane");
            let mut plane_state = previous_state.plane_state(plane_info.handle).unwrap().clone();
            plane_state.skip = false;
            // Note: we know that we had a cursor plane in the
            // previous frame, so we assume a simple location change
            // does not not to be tested
            plane_state.needs_test = false;
            let config = plane_state.config.as_mut().unwrap();
            config.properties.dst.loc = cursor_plane_location;
            frame_state.set_state(plane_info.handle, plane_state);
            return Some(plane_info.into());
        }

        trace!(
            "trying to render element {:?} on cursor {:?}",
            element.id(),
            plane_info.handle
        );

        let cursor_buffer_size = cursor_plane_size.to_logical(1).to_buffer(1, Transform::Normal);

        let cache_key = CursorContentKey::new(renderer, element).map(|content| CursorCacheKey {
            content,
            element_size,
            plane_size: cursor_plane_size,
            src: element.src(),
            element_transform: element.transform(),
            alpha: element.alpha(),
            output_transform,
            scale,
            post_blend: self.cursor_post_blend,
        });
        let cached = cache_key
            .as_ref()
            .and_then(|key| cursor_state.buffer_cache.get(key));

        let (cursor_buffer, framebuffer) = if let Some(cached) = cached {
            trace!("reusing cached cursor buffer for element {:?}", element.id());
            cached
        } else {
            // if we fail to create a buffer we can just return false and
            // force the cursor to be rendered on the primary plane
            let mut cursor_buffer = match cursor_state.allocator.create_buffer(
                cursor_plane_size.w as u32,
                cursor_plane_size.h as u32,
                DrmFourcc::Argb8888,
                &[DrmModifier::Linear],
            ) {
                Ok(buffer) => buffer,
                Err(err) => {
                    debug!("failed to create cursor buffer: {}", err);
                    return None;
                }
            };

            // if we fail to export a framebuffer for our buffer we can skip the rest
            let framebuffer = match cursor_state.framebuffer_exporter.add_framebuffer(
                self.surface.device_fd(),
                ExportBuffer::Allocator(&cursor_buffer),
                false,
            ) {
                Ok(Some(fb)) => fb,
                Ok(None) => {
                    debug!(
                        "failed to export framebuffer for cursor {:?}: no framebuffer available",
                        plane_info.handle
                    );
                    return None;
                }
                Err(err) => {
                    debug!(
                        "failed to export framebuffer for cursor {:?}: {}",
                        plane_info.handle, err
                    );
                    return None;
                }
            };

            #[cfg(not(feature = "renderer_pixman"))]
            if !copy_element_to_cursor_bo(
                renderer,
                element,
                element_size,
                cursor_plane_size,
                output_transform,
                &mut cursor_buffer,
            ) {
                tracing::trace!("failed to copy element to cursor bo, skipping element on cursor plane");
                return None;
            }

            #[cfg(feature = "renderer_pixman")]
            if !copy_element_to_cursor_bo(
                renderer,
                element,
                element_size,
                cursor_plane_size,
                output_transform,
                &mut cursor_buffer,
            ) {
                profiling::scope!("render cursor plane");
                tracing::trace!(
                    "cursor fast-path copy failed, falling back to rendering using offscreen buffer"
                );

                let Some(storage) = element.underlying_storage(renderer) else {
                    trace!("Can't obtain cursor's underlying storage");
                    return None;
                };

                let pixman_renderer = cursor_state.pixman_renderer.as_mut()?;

                // Create a pixman image from the source cursor data. This will either be set by the
                // client, or the compositor's choice.
                let cursor_texture = match storage {
                    UnderlyingStorage::Wayland(buffer) => pixman_renderer
                        .import_buffer(buffer, None, &[element.src().to_i32_up()])
                        .transpose()
                        .ok()
                        .flatten(),
                    UnderlyingStorage::Memory(memory) => {
                        let format = memory.format();
                        let size = memory.size();
                        let Ok(pixman_format) = pixman::FormatCode::try_from(format) else {
                            debug!("No pixman format for {format}");
                            return None;
                        };
                        unsafe {
                            match pixman::Image::from_raw_mut(
                                pixman_format,
                                size.w as usize,
                                size.h as usize,
                                memory.as_ptr() as *mut u32,
                                memory.stride() as usize,
                                false,
                            ) {
                                Ok(image) => Some(PixmanTexture::from(image)),
                                Err(e) => {
                                    debug!("pixman cursor: {e}");
                                    None
                                }
                            }
                        }
                    }
                    UnderlyingStorage::SolidColor(_) => None,
                }?;

                let ret = cursor_buffer
                    .map_mut::<_, Result<_, PixmanError>>(
                        0,
                        0,
                        cursor_buffer_size.w as u32,
                        cursor_buffer_size.h as u32,
                        |mbo| {
                            let plane_pixman_format =
                                pixman::FormatCode::try_from(DrmFourcc::Argb8888).unwrap();
                            let mut cursor_dst = unsafe {
                                pixman::Image::from_raw_mut(
                                    plane_pixman_format,
                                    mbo.width() as usize,
                                    mbo.height() as usize,
                                    mbo.buffer_mut().as_mut_ptr() as *mut u32,
                                    mbo.stride() as usize,
                                    false,
                                )
                            }
                            .map_err(|_| PixmanError::ImportFailed)?;
                            let mut framebuffer = pixman_renderer.bind(&mut cursor_dst)?;
                            let mut frame = pixman_renderer.render(
                                &mut framebuffer,
                                cursor_plane_size,
                                output_transform,
                            )?;
                            frame.clear(Color32F::TRANSPARENT, &[Rectangle::from_size(cursor_plane_size)])?;
                            let src = element.src();
                            let dst = Rectangle::from_size(element_geometry.size);
                            frame.render_texture_from_to(
                                &cursor_texture,
                                src,
                                dst,
                                &[dst],
                                &[],
                                element.transform(),
                                element.alpha(),
                            )?;
                            let _ = frame.finish()?.wait(); // what can we do?
                            Ok(())
                        },
                    )
                    .inspect_err(|err| debug!("Failed to map cursor buffer: {err}"))
                    .ok()?;

                if let Err(err) = ret {
                    debug!("{err}");
                    return None;
                }
            };

            let transform = if self.cursor_post_blend {
                self.cursor_buffer_transform_post_blend.as_ref()
            } else {
                self.cursor_buffer_transform.as_ref()
            };
            if let Some(transform) = transform {
                let res = cursor_buffer.map_mut(
                    0,
                    0,
                    cursor_plane_size.w as u32,
                    cursor_plane_size.h as u32,
                    |mbo| {
                        let stride = mbo.stride();
                        let size = (mbo.width(), mbo.height());
                        (transform.0)(mbo.buffer_mut(), stride, size);
                    },
                );
                if let Err(err) = res {
                    debug!("failed to apply cursor buffer transform: {err}");
                    return None;
                }
            }

            let cursor_buffer = Arc::new(cursor_buffer);
            let framebuffer = CachedDrmFramebuffer::new(DrmFramebuffer::Gbm(framebuffer));
            if let Some(key) = cache_key {
                cursor_state
                    .buffer_cache
                    .insert(key, cursor_buffer.clone(), framebuffer.clone());
            }
            (cursor_buffer, framebuffer)
        };
        self.cursor_buffer_transform_dirty = false;

        let src = Rectangle::from_size(cursor_buffer_size).to_f64();
        let dst = Rectangle::new(cursor_plane_location, cursor_plane_size);

        let config = PlaneConfig {
            properties: PlaneProperties {
                src,
                dst,
                alpha: 1.0,
                transform: Transform::Normal,
                format: framebuffer.format(),
            },
            buffer: DrmScanoutBuffer {
                buffer: ScanoutBuffer::Cursor(cursor_buffer),
                fb: framebuffer,
            },
            damage_clips: None,
            plane_claim,
            sync: None,
            color_pipeline: None,
        };
        let is_compatible = previous_state
            .plane_state(plane_info.handle)
            .map(|state| {
                state
                    .config
                    .as_ref()
                    .map(|other| {
                        // Note: We do not use the plane config `is_compatible` test
                        // here as we exclude the destination location from the test
                        other.properties.src == config.properties.src
                            && other.properties.dst.size == config.properties.dst.size
                            && other.properties.alpha == config.properties.alpha
                            && other.properties.transform == config.properties.transform
                            && other.properties.format == config.properties.format
                    })
                    .unwrap_or(false)
            })
            .unwrap_or(false);

        let plane_state = PlaneState {
            skip: false,
            // Note: we assume we only have to test if the plane is
            // not compatible. This should only happen if we either
            // had no cursor plane before or we did direct scan-out
            // on it. A simple re-position without re-render is
            // already handled earlier.
            needs_test: !is_compatible,
            element_state: Some(PlaneElementState {
                id: element.id().clone(),
                commit: element.current_commit(),
                z_index: element_zindex,
                cursor_size: Some(element_size),
                cursor_post_blend: self.cursor_post_blend,
            }),
            config: Some(config),
        };

        let res = if is_compatible {
            frame_state.set_state(plane_info.handle, plane_state);
            true
        } else {
            frame_state
                .test_state(
                    &self.surface,
                    self.supports_fencing,
                    plane_info.handle,
                    plane_state,
                    false,
                    PresentationMode::VSync,
                )
                .is_ok()
        };

        if res {
            cursor_state.previous_output_scale = Some(scale);
            cursor_state.previous_output_transform = Some(output_transform);
            Some(plane_info.into())
        } else {
            info!("failed to test cursor {:?} state", plane_info.handle);
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "trace", skip_all)]
    #[profiling::function]
    fn element_config<'a, R, E>(
        &mut self,
        renderer: &mut R,
        element: &E,
        element_zindex: usize,
        element_geometry: Rectangle<i32, Physical>,
        element_states: &'a mut IndexMap<Id, ElementState<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>,
        frame_state: &mut CompositorFrameState<A, F>,
        output_transform: Transform,
        output_geometry: Rectangle<i32, Physical>,
        allow_opaque_fallback: bool,
    ) -> Result<
        ElementPlaneConfig<
            'a,
            <A as Allocator>::Buffer,
            <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer,
        >,
        ExportBufferError,
    >
    where
        R: Renderer,
        E: RenderElement<R>,
    {
        let element_id = element.id();

        // We can only try to do direct scan-out for element that provide a underlying storage
        let underlying_storage = element
            .underlying_storage(renderer)
            .ok_or(ExportBufferError::NoUnderlyingStorage)?;

        let export_buffer = ExportBuffer::from_underlying_storage(&underlying_storage)
            .ok_or(ExportBufferError::Unsupported)?;

        if !self.framebuffer_exporter.can_add_framebuffer(&export_buffer) {
            return Err(ExportBufferError::Unsupported);
        }

        // First we try to find a state in our new states, this is important if
        // we got the same id multiple times. If we can't find it we use the previous
        // state if available
        if !element_states.contains_key(element_id) {
            let previous_fb_cache = self
                .previous_element_states
                .get_mut(element_id)
                // Note: We can mem::take the old fb_cache here here as we guarantee that
                // the element state will always overwrite the current state at the end of render_frame
                .map(|state| std::mem::take(&mut state.fb_cache))
                .unwrap_or_default();
            element_states.insert(
                element_id.clone(),
                ElementState {
                    instances: SmallVec::new(),
                    fb_cache: previous_fb_cache,
                },
            );
        }
        let element_fb_cache: &mut ElementFramebufferCache<
            <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer,
        > = element_states
            .get_mut(element_id)
            .map(|state| &mut state.fb_cache)
            .unwrap();

        let element_cache_key =
            ElementFramebufferCacheKey::from_underlying_storage(&underlying_storage, allow_opaque_fallback)
                .ok_or(ExportBufferError::Unsupported)?;
        let cached_fb = element_fb_cache.get(&element_cache_key);

        if cached_fb.is_none() {
            trace!(
                "no per-element cached fb for element {:?} underlying storage {:?}",
                element_id, &underlying_storage
            );

            // can_add_framebuffer() was checked above, including any current device/node
            // policy. Reusing an import must not bypass that decision.
            let fb = if let Some(fb) = self.retained_framebuffers.get(&element_cache_key) {
                Ok(fb)
            } else {
                self.framebuffer_exporter
                    .add_framebuffer(self.surface.device_fd(), export_buffer, allow_opaque_fallback)
                    .map_err(|err| {
                        debug!("failed to add framebuffer: {:?}", err);
                        ExportBufferError::ExportFailed
                    })
                    .and_then(|fb| {
                        fb.map(|fb| CachedDrmFramebuffer::new(DrmFramebuffer::Exporter(fb)))
                            .ok_or(ExportBufferError::Unsupported)
                    })
            };

            if fb.is_err() {
                debug!(
                    "could not import framebuffer for element {:?} underlying storage {:?}",
                    element_id, &underlying_storage
                );
            }

            element_fb_cache.insert(element_cache_key.clone(), fb);
        } else {
            trace!(
                "using cached fb for element {:?} underlying storage {:?}",
                element_id, &underlying_storage
            );
        }

        let fb: &CachedDrmFramebuffer<<F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer> =
            element_fb_cache.get(&element_cache_key).unwrap()?;
        self.retained_framebuffers.insert(element_cache_key, fb.clone());

        let src = element.src();
        let dst = output_transform.transform_rect_in(element_geometry, &output_geometry.size);
        // the output transform we are passed is already inverted to represent CW rotation (this is done to match what the
        // renderer is doing), but drm and the elements actually use/expect CCW rotation. to solve this we just invert
        // the transform again here.
        let transform = apply_output_transform(
            apply_underlying_storage_transform(element.transform(), &underlying_storage),
            output_transform.invert(),
        );
        let alpha = element.alpha();
        let properties = PlaneProperties {
            src,
            dst,
            alpha,
            transform,
            format: fb.format(),
        };
        let buffer: DrmScanoutBuffer<
            <A as Allocator>::Buffer,
            <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer,
        > = ScanoutBuffer::from_underlying_storage(underlying_storage)
            .map(|buffer| DrmScanoutBuffer {
                fb: fb.clone(),
                buffer,
            })
            .ok_or(ExportBufferError::Unsupported)?;

        if !element_states
            .get(element_id)
            .unwrap()
            .instances
            .iter()
            .any(|i| i.properties == properties)
        {
            let overlay_bitmask =
                self.planes
                    .overlay
                    .iter()
                    .enumerate()
                    .fold(0u32, |mut acc, (index, plane)| {
                        if frame_state.is_assigned(plane.handle) {
                            acc |= 1 << index;
                        }
                        acc
                    });
            let cursor_bitmask =
                self.planes
                    .cursor
                    .iter()
                    .enumerate()
                    .fold(0u32, |mut acc, (index, plane)| {
                        if frame_state.is_assigned(plane.handle) {
                            acc |= 1 << index;
                        }
                        acc
                    });
            let current_plane_snapshot = PlanesSnapshot {
                primary: frame_state.is_assigned(self.surface.plane()),
                cursor_bitmask,
                overlay_bitmask,
            };

            let element_state = element_states.get_mut(element_id).unwrap();
            element_state.instances.push(ElementInstanceState {
                properties,
                active_planes: current_plane_snapshot,
                failed_planes: Default::default(),
            });

            if let Some(previous_state) = self.previous_element_states.get(element_id) {
                // lets look if we find a previous instance with exactly the same properties.
                // if we find one we can test if nothing changed and re-use the failed tests
                let matching_instance = previous_state
                    .instances
                    .iter()
                    .find(|i| i.properties == properties);

                if let Some(matching_instance) = matching_instance {
                    if current_plane_snapshot == matching_instance.active_planes {
                        let previous_frame_state = self
                            .pending_frame
                            .as_ref()
                            .map(|pending| &pending.frame)
                            .unwrap_or(&self.current_frame);

                        // Note: we ignore the cursor plane here as this would result
                        // in constant re-tests of cursor moves and we do not expect
                        // that to influence the test state of our elements.
                        // Adding or removing cursor can influence the other planes, but
                        // is already covered in the active planes check.
                        let primary_plane_changed = if current_plane_snapshot.primary {
                            frame_state.plane_properties(self.surface.plane())
                                != previous_frame_state.plane_properties(self.surface.plane())
                        } else {
                            false
                        };

                        let overlay_plane_changed =
                            self.planes.overlay.iter().enumerate().any(|(index, plane)| {
                                // we only want to test planes that are currently in use
                                if current_plane_snapshot.overlay_bitmask & (1 << index) == 0 {
                                    return false;
                                }

                                frame_state.plane_properties(plane.handle)
                                    != previous_frame_state.plane_properties(plane.handle)
                            });

                        if !(primary_plane_changed || overlay_plane_changed) {
                            // we now know that nothing changed and we can assume any previously failed
                            // test will again fail
                            let instance_state = element_state
                                .instances
                                .iter_mut()
                                .find(|i| i.properties == properties)
                                .unwrap();
                            instance_state.failed_planes = matching_instance.failed_planes;
                        }
                    }
                }
            }
        }

        let failed_planes = element_states
            .get_mut(element_id)
            .unwrap()
            .instances
            .iter_mut()
            .find_map(|i| {
                if i.properties == properties {
                    Some(&mut i.failed_planes)
                } else {
                    None
                }
            })
            .unwrap();

        Ok(ElementPlaneConfig {
            properties,
            z_index: element_zindex,
            geometry: element_geometry,
            buffer,
            failed_planes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "trace", skip_all)]
    #[profiling::function]
    fn try_assign_overlay_plane<'a, R, E>(
        &mut self,
        renderer: &mut R,
        element: &'a E,
        element_zindex: usize,
        element_geometry: Rectangle<i32, Physical>,
        element_is_opaque: bool,
        element_states: &mut IndexMap<Id, ElementState<<F as ExportFramebuffer<A::Buffer>>::Framebuffer>>,
        primary_plane_elements: &[&'a E],
        scale: Scale<f64>,
        frame_state: &mut CompositorFrameState<A, F>,
        output_transform: Transform,
        output_geometry: Rectangle<i32, Physical>,
        frame_flags: FrameFlags,
        presentation_mode: PresentationMode,
    ) -> Result<PlaneAssignment, Option<RenderingReason>>
    where
        R: Renderer,
        E: RenderElement<R>,
    {
        if !frame_flags.contains(FrameFlags::ALLOW_OVERLAY_PLANE_SCANOUT) {
            return Err(None);
        }

        // only try to assign elements on an overlay plane that indicate so
        if element.kind() != Kind::ScanoutCandidate && element.kind() != Kind::Cursor {
            trace!(
                "skipping element {:?} on overlay plane(s), element kind not scanout-candidate/cursor",
                element.id(),
            );
            return Err(None);
        }

        let element_id = element.id();

        // Check if we have a free plane, otherwise we can exit early
        if self
            .planes
            .overlay
            .iter()
            .all(|plane| frame_state.is_assigned(plane.handle))
        {
            trace!(
                "skipping overlay planes for element {:?}, no free planes",
                element_id
            );
            return Err(None);
        }

        let element_config = self.element_config(
            renderer,
            element,
            element_zindex,
            element_geometry,
            element_states,
            frame_state,
            output_transform,
            output_geometry,
            false,
        )?;

        let overlaps_with_primary_plane_element = primary_plane_elements.iter().any(|e| {
            let other_geometry = e.geometry(scale);
            other_geometry.overlaps(element_config.geometry)
        });

        // An underlay forces primary-plane composition. Its hole must therefore be
        // visible through the swapchain framebuffer, regardless of a scanout placeholder.
        let primary_plane_has_alpha = !self.primary_is_opaque && has_alpha(self.swapchain.format());

        let previous_frame_state = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame);

        // We consider a plane compatible if the z-index of the previous assigned
        // element is or equal to our z-index and the properties (src/dst/format/...)
        // are equal. The reason for the z-index limitation is that we do not want
        // to assign ourself to the same plane if our z-index changed. That could
        // result in assigning the element on a lower plane as necessary and then
        // blocking direct scan-out for some other element
        let is_plane_compatible = |plane: &&PlaneInfo| {
            previous_frame_state
                .plane_state(plane.handle)
                .map(|state| {
                    state
                        .element_state
                        .as_ref()
                        .map(|state| state.z_index <= element_config.z_index)
                        .unwrap_or(false)
                        && state
                            .config
                            .as_ref()
                            .map(|config| config.properties.is_compatible(&element_config.properties))
                            .unwrap_or(false)
                })
                .unwrap_or(false)
        };

        let mut test_overlay_plane = |plane: &PlaneInfo,
                                      element_config: &ElementPlaneConfig<
            '_,
            <A as Allocator>::Buffer,
            <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer,
        >| {
            // something is already assigned to our overlay plane
            if frame_state.is_assigned(plane.handle) {
                trace!(
                    "skipping {:?} with zpos {:?} for element {:?}, already has element assigned, skipping",
                    plane.handle, plane.zpos, element_id,
                );
                return Err(None);
            }

            // test if the plane represents an underlay
            let is_underlay =
                self.surface.plane_info().zpos.unwrap_or_default() > plane.zpos.unwrap_or_default();

            if is_underlay && !(element_is_opaque && primary_plane_has_alpha) {
                trace!(
                    "skipping direct scan-out on underlay {:?} with zpos {:?}, element {:?} is not opaque or primary plane has no alpha channel",
                    plane.handle, plane.zpos, element_id
                );
                return Err(None);
            }

            // if the element overlaps with an element on
            // the primary plane and is not an underlay
            // we can not assign it to any overlay plane
            if overlaps_with_primary_plane_element && !is_underlay {
                trace!(
                    "skipping direct scan-out on {:?} with zpos {:?}, element {:?} overlaps with element on primary plane",
                    plane.handle, plane.zpos, element_id,
                );
                return Err(None);
            }

            let overlaps_with_plane_underneath = self
                .planes
                .overlay
                .iter()
                .filter(|info| {
                    info.handle != plane.handle
                        && info.zpos.unwrap_or_default() <= plane.zpos.unwrap_or_default()
                })
                .any(|overlapping_plane| {
                    frame_state.overlaps(overlapping_plane.handle, element_config.geometry)
                });

            // if we overlap we a plane below which already
            // has an element assigned we can not use the
            // plane for direct scan-out
            if overlaps_with_plane_underneath {
                trace!(
                    "skipping direct scan-out on {:?} with zpos {:?}, element {:?} geometry {:?} overlaps with plane underneath",
                    plane.handle, plane.zpos, element_id, element_config.geometry,
                );
                return Err(None);
            }

            self.try_assign_plane(
                element,
                element_config,
                plane,
                scale,
                frame_state,
                presentation_mode,
            )
        };

        // First try to assign the element to a compatible plane, this can save us
        // from some atomic testing
        for plane in self.planes.overlay.iter().filter(is_plane_compatible) {
            if let Ok(plane_assignment) = test_overlay_plane(plane, &element_config) {
                trace!(
                    "assigned element {:?} geometry {:?} to compatible {:?} with zpos {:?}",
                    element_id, element_config.geometry, plane.handle, plane.zpos,
                );
                return Ok(plane_assignment);
            }
        }

        // If we found no compatible plane fall back to walk all available planes
        let mut rendering_reason: Option<RenderingReason> = None;
        for (index, plane) in self.planes.overlay.iter().enumerate() {
            // if the tested element state already tells us that this failed skip the test
            if element_config.failed_planes.overlay_bitmask & (1 << index) != 0 {
                trace!(
                    "skipping direct scan-out on {:?} with zpos {:?}, element {:?} geometry {:?}, test already known to fail",
                    plane.handle, plane.zpos, element_id, element_config.geometry,
                );
                rendering_reason =
                    rendering_reason.or(Some(if presentation_mode == PresentationMode::Async {
                        RenderingReason::AsyncScanoutFailed
                    } else {
                        RenderingReason::ScanoutFailed
                    }));
                continue;
            }

            match test_overlay_plane(plane, &element_config) {
                Ok(plane) => return Ok(plane),
                Err(err) => {
                    // if the test failed save that in the tested element state
                    if matches!(
                        err,
                        Some(RenderingReason::ScanoutFailed) | Some(RenderingReason::AsyncScanoutFailed)
                    ) {
                        element_config.failed_planes.overlay_bitmask |= 1 << index;
                    }

                    rendering_reason = rendering_reason.or(err)
                }
            }
        }

        Err(rendering_reason)
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "trace", skip_all)]
    #[profiling::function]
    fn try_assign_plane<R, E>(
        &self,
        element: &E,
        element_config: &ElementPlaneConfig<
            '_,
            <A as Allocator>::Buffer,
            <F as ExportFramebuffer<<A as Allocator>::Buffer>>::Framebuffer,
        >,
        plane: &PlaneInfo,
        scale: Scale<f64>,
        frame_state: &mut CompositorFrameState<A, F>,
        presentation_mode: PresentationMode,
    ) -> Result<PlaneAssignment, Option<RenderingReason>>
    where
        R: Renderer,
        E: RenderElement<R>,
    {
        let element_id = element.id();

        let plane_claim = match self.surface.claim_plane(plane.handle) {
            Some(claim) => claim,
            None => {
                trace!("failed to claim {:?} for element {:?}", plane.handle, element_id);
                return Err(None);
            }
        };

        // Elements with a color transform may only reach a plane whose pipeline can express
        // it; without color transform state, elements the current policy denies must be
        // rendered instead.
        let is_primary = plane.handle == self.surface.plane();
        let format = element_config.properties.format.code;
        let color_pipeline = match self.scanout_color_pipeline(element_id, plane.handle, format) {
            Ok(pipeline) if is_primary => self.with_post_blend_reset(pipeline),
            Ok(pipeline) => pipeline,
            Err(()) => match is_primary
                .then(|| self.post_blend_offload_pipeline(element_id, format, frame_state))
                .flatten()
            {
                Some(pipeline) => {
                    trace!(
                        "scanning out element {:?} on primary {:?} with the encode offloaded behind blending",
                        element_id, plane.handle,
                    );
                    Some(pipeline)
                }
                None => {
                    trace!(
                        "skipping direct scan-out on {:?} with zpos {:?} for element {:?}, color transform not expressible",
                        plane.handle, plane.zpos, element_id,
                    );
                    return Err(Some(RenderingReason::ColorTransformUnsupported));
                }
            },
        };

        // Try to assign the element to a plane
        trace!(
            "testing direct scan-out for element {:?} on {:?} with zpos {:?}: fb: {:?}, element_geometry: {:?}",
            element_id, plane.handle, plane.zpos, &element_config.buffer.fb, element_config.geometry
        );

        if presentation_mode == PresentationMode::Async {
            // For async page flips we want to make sure to avoid unnecessary testing.
            // If we know the supported formats we will make sure to only test if the
            // buffer format is actually supported.
            //
            // If we don't know because the driver does not announce async formats we
            // will take the slower path and test what actually works.
            // At the time of writing only the intel driver supports the async formats.
            let async_format_might_supported = plane
                .formats_async
                .as_ref()
                .map(|formats| formats.contains(&element_config.properties.format))
                .unwrap_or(true);

            if !async_format_might_supported {
                trace!(
                    "skipping direct scan-out on {:?} with zpos {:?} for element {:?}, async format {:?} not supported",
                    plane.handle, plane.zpos, element_id, element_config.properties.format,
                );
                return Err(Some(RenderingReason::AsyncFormatUnsupported));
            }
        } else if !plane.formats.contains(&element_config.properties.format) {
            trace!(
                "skipping direct scan-out on {:?} with zpos {:?} for element {:?}, format {:?} not supported",
                plane.handle, plane.zpos, element_id, element_config.properties.format,
            );
            return Err(Some(RenderingReason::FormatUnsupported));
        }

        let previous_state = self
            .pending_frame
            .as_ref()
            .map(|pending| &pending.frame)
            .unwrap_or(&self.current_frame);

        let previous_commit = previous_state.plane_state(plane.handle).and_then(|state| {
            state.element_state.as_ref().and_then(|state| {
                if state.id == *element_id {
                    Some(state.commit)
                } else {
                    None
                }
            })
        });

        let element_damage = element.damage_since(scale, previous_commit);
        let has_element_damage = !element_damage.is_empty();

        // Damage were applied buffer transform to be in physical-space. We need to invert it to go
        // back to buffer-coordinate. We'll apply the same transform to the element geometry for
        // scale computation as it's already in physical space.
        let transform = element.transform().invert();
        let damage_clips = if has_element_damage {
            cached_damage_clips(
                &self.surface,
                &self.plane_damage_cache,
                plane.handle,
                element_config.properties.src,
                element_config.geometry,
                transform,
                transform,
                element_damage,
            )
            .ok()
            .flatten()
        } else {
            None
        };

        let config = PlaneConfig {
            properties: element_config.properties,
            buffer: element_config.buffer.clone(),
            damage_clips,
            plane_claim,
            sync: element_config
                .buffer
                .buffer
                .acquire_point(self.signaled_fence.as_ref()),
            color_pipeline,
        };

        let is_compatible = previous_state
            .plane_state(plane.handle)
            .map(|state| {
                state
                    .config
                    .as_ref()
                    .map(|c| c.is_compatible(&config))
                    .unwrap_or(false)
            })
            .unwrap_or(false);

        // We can only skip the plane update if we have no damage and if
        // the src/dst/alpha properties are unchanged. Also we can not skip if
        // the fb did change (this includes the case where we previously
        // had not assigned anything to the plane)
        let skip = !has_element_damage
            && previous_state
                .plane_state(plane.handle)
                .map(|state| {
                    state
                        .config
                        .as_ref()
                        .map(|c| is_compatible && c.buffer.fb == config.buffer.fb)
                        .unwrap_or(false)
                })
                .unwrap_or(false);

        let plane_state = PlaneState {
            skip,
            needs_test: true,
            element_state: Some(PlaneElementState {
                id: element_id.clone(),
                commit: element.current_commit(),
                z_index: element_config.z_index,
                cursor_size: None,
                cursor_post_blend: false,
            }),
            config: Some(config),
        };

        // The previous state may already have moved from pending_frame to current_frame after
        // vblank. Keep its accepted mode with the frame so that this common case can reuse the
        // test too. VRR changes can require re-testing even without a pending modeset.
        let can_skip_test = previous_state.can_skip_plane_test(
            is_compatible,
            !self.reset_pending && !self.surface.commit_pending(),
            FramePresentationState {
                mode: presentation_mode,
                vrr: self.surface.vrr_enabled(),
            },
        );

        let res = if can_skip_test {
            trace!(
                "skipping atomic test for compatible element {:?} on {:?} with zpos {:?}",
                element_id, plane.handle, plane.zpos,
            );
            frame_state.set_state(plane.handle, plane_state);
            true
        } else {
            // Async page flips are a bit special as they are only allowed to
            // change the fb_id, damage rects and fence. An async page flip will
            // fail if we change anything else, including enabling the plane or
            // changing the position.
            //
            // So how to we get the element on the plane if the plane support the format
            // but we are not allowed to enable the plane?
            // We will lie here and do a non async test to check if we can even put the
            // element on the plane. This will make the async page flip fail, but might
            // put the element on it and allow the next async flip to succeed.
            // The next test will detect that the presentation mode has changed and the
            // plane is compatible, in which case we will do an async test commit.
            // If this fails we are out of luck and the element won't be put on a plane.
            // The logic around failed planes should prevent a test cycle.
            let presentation_mode_test = if is_compatible {
                presentation_mode
            } else {
                PresentationMode::VSync
            };

            frame_state
                .test_state(
                    &self.surface,
                    self.supports_fencing,
                    plane.handle,
                    plane_state,
                    false,
                    presentation_mode_test,
                )
                .is_ok()
        };

        if res {
            trace!(
                "successfully assigned element {:?} to {:?} with zpos {:?} for direct scan-out",
                element_id, plane.handle, plane.zpos,
            );

            Ok(plane.into())
        } else {
            trace!(
                "skipping direct scan-out on {:?} with zpos {:?} for element {:?}, test failed",
                plane.handle, plane.zpos, element_id
            );

            if presentation_mode == PresentationMode::Async {
                Err(Some(RenderingReason::AsyncScanoutFailed))
            } else {
                Err(Some(RenderingReason::ScanoutFailed))
            }
        }
    }

    /// Clear the surface, setting DPMS state to off, disabling all planes,
    /// and clearing the pending frame.
    ///
    /// Calling [`queue_frame`][Self::queue_frame] will re-enable.
    pub fn clear(&mut self) -> Result<(), DrmError> {
        self.surface.clear()?;
        self.plane_damage_cache.get_mut().clear();
        self.retained_framebuffers.entries.clear();
        self.forget_failed_planes();
        self.previous_primary_slot = None;

        PreparedFrame::discard_after_disable(
            &mut self.current_frame,
            &mut self.pending_frame,
            &mut self.queued_frame,
            &mut self.next_frame,
        );

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn cached_damage_clips(
    surface: &DrmSurface,
    caches: &RefCell<HashMap<plane::Handle, Option<DamageClipsCache<PlaneDamageClips>>>>,
    plane: plane::Handle,
    src: Rectangle<f64, BufferCoords>,
    dst: Rectangle<i32, Physical>,
    dst_transform: Transform,
    damage_transform: Transform,
    damage: impl IntoIterator<Item = Rectangle<i32, Physical>>,
) -> std::io::Result<Option<PlaneDamageClips>> {
    let mut caches = caches.borrow_mut();
    let cache = caches.entry(plane).or_insert_with(|| {
        let supported =
            !surface.is_legacy() && plane_has_property(surface, plane, "FB_DAMAGE_CLIPS").unwrap_or(true);
        supported.then(DamageClipsCache::default)
    });
    let Some(cache) = cache else {
        return Ok(None);
    };
    let rects = damage_clip_rects(src, dst, dst_transform, damage_transform, damage);
    cache.get_or_create(rects, |rects| {
        PlaneDamageClips::from_rects(surface.device_fd(), rects)
    })
}

/// Upper bound for the resolved-color-pipeline cache; entries are keyed by (plane, transform)
/// and a frame only ever uses a handful of distinct transforms.
const RESOLVED_COLOR_PIPELINE_CACHE_SIZE: usize = 32;

/// Discovers the color pipelines of all planes the compositor may use.
fn discover_plane_color_pipelines(
    surface: &DrmSurface,
    planes: &Planes,
) -> HashMap<plane::Handle, Vec<ColorPipeline>> {
    let mut map = HashMap::new();
    let handles = std::iter::once(surface.plane())
        .chain(planes.overlay.iter().map(|info| info.handle))
        .chain(planes.cursor.iter().map(|info| info.handle));
    for handle in handles {
        match surface.plane_color_pipelines(handle) {
            Ok(pipelines) => {
                if !pipelines.is_empty() {
                    map.insert(handle, pipelines);
                }
            }
            Err(err) => {
                debug!("failed to query color pipelines of {handle:?}: {err:?}");
            }
        }
    }
    map
}

#[inline]
fn apply_underlying_storage_transform(
    element_transform: Transform,
    storage: &UnderlyingStorage<'_>,
) -> Transform {
    match storage {
        UnderlyingStorage::Wayland(buffer) => {
            if buffer_y_inverted(buffer).unwrap_or(false) {
                match element_transform {
                    Transform::Normal => Transform::Flipped,
                    Transform::_90 => Transform::Flipped90,
                    Transform::_180 => Transform::Flipped180,
                    Transform::_270 => Transform::Flipped270,
                    Transform::Flipped => Transform::Normal,
                    Transform::Flipped90 => Transform::_90,
                    Transform::Flipped180 => Transform::_180,
                    Transform::Flipped270 => Transform::_270,
                }
            } else {
                element_transform
            }
        }
        UnderlyingStorage::Memory { .. } => element_transform,
        UnderlyingStorage::SolidColor(_) => element_transform,
    }
}

#[inline]
fn apply_output_transform(transform: Transform, output_transform: Transform) -> Transform {
    match (transform, output_transform) {
        (Transform::Normal, output_transform) => output_transform,

        (Transform::_90, Transform::Normal) => Transform::_270,
        (Transform::_90, Transform::_90) => Transform::Normal,
        (Transform::_90, Transform::_180) => Transform::_90,
        (Transform::_90, Transform::_270) => Transform::_180,
        (Transform::_90, Transform::Flipped) => Transform::Flipped270,
        (Transform::_90, Transform::Flipped90) => Transform::Flipped,
        (Transform::_90, Transform::Flipped180) => Transform::Flipped90,
        (Transform::_90, Transform::Flipped270) => Transform::Flipped180,

        (Transform::_180, Transform::Normal) => Transform::_180,
        (Transform::_180, Transform::_90) => Transform::_270,
        (Transform::_180, Transform::_180) => Transform::Normal,
        (Transform::_180, Transform::_270) => Transform::_90,
        (Transform::_180, Transform::Flipped) => Transform::Flipped180,
        (Transform::_180, Transform::Flipped90) => Transform::Flipped270,
        (Transform::_180, Transform::Flipped180) => Transform::Flipped,
        (Transform::_180, Transform::Flipped270) => Transform::Flipped90,

        (Transform::_270, Transform::Normal) => Transform::_90,
        (Transform::_270, Transform::_90) => Transform::_180,
        (Transform::_270, Transform::_180) => Transform::_270,
        (Transform::_270, Transform::_270) => Transform::Normal,
        (Transform::_270, Transform::Flipped) => Transform::Flipped90,
        (Transform::_270, Transform::Flipped90) => Transform::Flipped180,
        (Transform::_270, Transform::Flipped180) => Transform::Flipped270,
        (Transform::_270, Transform::Flipped270) => Transform::Flipped,

        (Transform::Flipped, Transform::Normal) => Transform::Flipped,
        (Transform::Flipped, Transform::_90) => Transform::Flipped90,
        (Transform::Flipped, Transform::_180) => Transform::Flipped180,
        (Transform::Flipped, Transform::_270) => Transform::Flipped270,
        (Transform::Flipped, Transform::Flipped) => Transform::Normal,
        (Transform::Flipped, Transform::Flipped90) => Transform::_90,
        (Transform::Flipped, Transform::Flipped180) => Transform::_180,
        (Transform::Flipped, Transform::Flipped270) => Transform::_270,

        (Transform::Flipped90, Transform::Normal) => Transform::Flipped270,
        (Transform::Flipped90, Transform::_90) => Transform::Flipped,
        (Transform::Flipped90, Transform::_180) => Transform::Flipped90,
        (Transform::Flipped90, Transform::_270) => Transform::Flipped180,
        (Transform::Flipped90, Transform::Flipped) => Transform::_270,
        (Transform::Flipped90, Transform::Flipped90) => Transform::Normal,
        (Transform::Flipped90, Transform::Flipped180) => Transform::_90,
        (Transform::Flipped90, Transform::Flipped270) => Transform::_180,

        (Transform::Flipped180, Transform::Normal) => Transform::Flipped180,
        (Transform::Flipped180, Transform::_90) => Transform::Flipped270,
        (Transform::Flipped180, Transform::_180) => Transform::Flipped,
        (Transform::Flipped180, Transform::_270) => Transform::Flipped90,
        (Transform::Flipped180, Transform::Flipped) => Transform::_180,
        (Transform::Flipped180, Transform::Flipped90) => Transform::_270,
        (Transform::Flipped180, Transform::Flipped180) => Transform::Normal,
        (Transform::Flipped180, Transform::Flipped270) => Transform::_90,

        (Transform::Flipped270, Transform::Normal) => Transform::Flipped90,
        (Transform::Flipped270, Transform::_90) => Transform::Flipped180,
        (Transform::Flipped270, Transform::_180) => Transform::Flipped270,
        (Transform::Flipped270, Transform::_270) => Transform::Flipped,
        (Transform::Flipped270, Transform::Flipped) => Transform::_90,
        (Transform::Flipped270, Transform::Flipped90) => Transform::_180,
        (Transform::Flipped270, Transform::Flipped180) => Transform::_270,
        (Transform::Flipped270, Transform::Flipped270) => Transform::Normal,
    }
}

#[profiling::function]
fn copy_element_to_cursor_bo<R, E>(
    renderer: &mut R,
    element: &E,
    element_size: Size<i32, Physical>,
    cursor_size: Size<i32, Physical>,
    output_transform: Transform,
    bo: &mut GbmBuffer,
) -> bool
where
    R: Renderer,
    E: RenderElement<R>,
{
    // Without access to the underlying storage we can not copy anything
    let Some(underlying_storage) = element.underlying_storage(renderer) else {
        return false;
    };

    let element_src = element.src();
    let element_scale = element_src.size / element_size.to_f64();

    // We only copy if no crop, scale or transform is active
    if element_src.loc != Point::default()
        || element_scale != Scale::from(1f64)
        || element.transform() != Transform::Normal
        || output_transform != Transform::Normal
    {
        return false;
    }

    let bo_format = bo.format().code;
    let bo_stride = bo.stride() as usize;
    let bo_len = bo_stride * bo.height() as usize;

    let mut copy_to_bo = |src: &[u8], src_stride: usize, src_bpp: usize, src_width: i32, src_height: i32| {
        if src_stride == bo_stride && src.len() <= bo_len {
            bo.write(src).is_ok()
        } else {
            let res = bo.map_mut(0, 0, cursor_size.w as u32, cursor_size.h as u32, |mbo| {
                let dst = mbo.buffer_mut();
                let row_len = src_width as usize * (src_bpp / 8);
                for row in 0..src_height {
                    let src_row_start = row as usize * src_stride;
                    let src_row_end = src_row_start + row_len;
                    let Some(src_row) = src.get(src_row_start..src_row_end) else {
                        return false;
                    };
                    let dst_row_start = row as usize * bo_stride;
                    let dst_row_end = dst_row_start + row_len;
                    let Some(dst_row) = dst.get_mut(dst_row_start..dst_row_end) else {
                        return false;
                    };
                    dst_row.copy_from_slice(src_row);
                }
                true
            });
            res.unwrap_or(false)
        }
    };

    match underlying_storage {
        UnderlyingStorage::Wayland(buffer) => {
            // Only shm buffers are supported for copy
            shm::with_buffer_contents(buffer, |ptr, len, data| {
                let Some(format) = shm::shm_format_to_fourcc(data.format) else {
                    return false;
                };

                if format != bo_format {
                    return false;
                };

                let expected_len = (data.stride * data.height) as usize;
                if data.offset as usize + expected_len > len {
                    return false;
                };

                let Some(bpp) = get_bpp(format) else {
                    return false;
                };

                copy_to_bo(
                    unsafe { std::slice::from_raw_parts(ptr.offset(data.offset as isize), expected_len) },
                    data.stride as usize,
                    bpp,
                    data.width,
                    data.height,
                )
            })
            .unwrap_or(false)
        }
        UnderlyingStorage::Memory(memory) => {
            let format = memory.format();
            if format != bo_format {
                return false;
            };
            let size = memory.size();
            let Some(bpp) = get_bpp(format) else {
                return false;
            };

            copy_to_bo(memory, memory.stride() as usize, bpp, size.w, size.h)
        }
        UnderlyingStorage::SolidColor(_) => false,
    }
}

struct CachedDrmFramebuffer<B: Framebuffer>(Arc<DrmFramebuffer<B>>);

impl<B: Framebuffer> PartialEq for CachedDrmFramebuffer<B> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        AsRef::<framebuffer::Handle>::as_ref(&self) == AsRef::<framebuffer::Handle>::as_ref(&other)
    }
}

impl<B: Framebuffer + std::fmt::Debug> std::fmt::Debug for CachedDrmFramebuffer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("CachedDrmFramebuffer").field(&self.0).finish()
    }
}

impl<B: Framebuffer> CachedDrmFramebuffer<B> {
    #[inline]
    fn new(buffer: DrmFramebuffer<B>) -> Self {
        CachedDrmFramebuffer(Arc::new(buffer))
    }
}

impl<B: Framebuffer> Clone for CachedDrmFramebuffer<B> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<B: Framebuffer> AsRef<framebuffer::Handle> for CachedDrmFramebuffer<B> {
    #[inline]
    fn as_ref(&self) -> &framebuffer::Handle {
        (*self.0).as_ref()
    }
}

impl<B: Framebuffer> Framebuffer for CachedDrmFramebuffer<B> {
    #[inline]
    fn format(&self) -> drm_fourcc::DrmFormat {
        (*self.0).format()
    }
}

/// Errors thrown by a [`DrmCompositor`]
#[derive(Debug, thiserror::Error)]
pub enum FrameError<
    A: std::error::Error + Send + Sync + 'static,
    B: std::error::Error + Send + Sync + 'static,
    F: std::error::Error + Send + Sync + 'static,
> {
    /// Failed to claim the primary plane
    #[error("Failed to claim the primary plane")]
    PrimaryPlaneClaimFailed,
    /// No supported pixel format for the given plane could be determined
    #[error("No supported plane buffer format found")]
    NoSupportedPlaneFormat,
    /// No supported pixel format for the given renderer could be determined
    #[error("No supported renderer buffer format found")]
    NoSupportedRendererFormat,
    /// The swapchain is exhausted, you need to call `frame_submitted`
    #[error("Failed to allocate a new buffer")]
    NoFreeSlotsError,
    /// Error accessing the drm device
    #[error("The underlying drm surface encountered an error: {0}")]
    DrmError(#[from] DrmError),
    /// Error during buffer allocation
    #[error("The underlying allocator encountered an error: {0}")]
    Allocator(#[source] A),
    /// Error during exporting the buffer as dmabuf
    #[error("Failed to export the allocated buffer as dmabuf: {0}")]
    AsDmabufError(#[source] B),
    /// Error during exporting a framebuffer
    #[error("The framebuffer export encountered an error: {0}")]
    FramebufferExport(#[source] F),
    /// No framebuffer available
    #[error("No framebuffer available")]
    NoFramebuffer,
    /// The frame is empty
    ///
    /// Possible reasons include not calling `render_frame` prior to
    /// `queue_frame` or trying to queue a frame without changes.
    #[error("No frame has been prepared or it does not contain any changes")]
    EmptyFrame,
}

/// Error returned from [`DrmCompositor::render_frame`]
#[derive(thiserror::Error)]
pub enum RenderFrameError<
    A: std::error::Error + Send + Sync + 'static,
    B: std::error::Error + Send + Sync + 'static,
    F: std::error::Error + Send + Sync + 'static,
    R: std::error::Error,
> {
    /// Preparing the frame encountered an error
    #[error(transparent)]
    PrepareFrame(#[from] FrameError<A, B, F>),
    /// Rendering the frame encountered en error
    #[error(transparent)]
    RenderFrame(#[from] OutputDamageTrackerError<R>),
}

impl<A, B, F, R> std::fmt::Debug for RenderFrameError<A, B, F, R>
where
    A: std::error::Error + Send + Sync + 'static,
    B: std::error::Error + Send + Sync + 'static,
    F: std::error::Error + Send + Sync + 'static,
    R: std::error::Error,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PrepareFrame(arg0) => f.debug_tuple("PrepareFrame").field(arg0).finish(),
            Self::RenderFrame(arg0) => f.debug_tuple("RenderFrame").field(arg0).finish(),
        }
    }
}

impl<
    A: std::error::Error + Send + Sync + 'static,
    B: std::error::Error + Send + Sync + 'static,
    F: std::error::Error + Send + Sync + 'static,
> From<FrameError<A, B, F>> for SwapBuffersError
{
    #[inline]
    fn from(err: FrameError<A, B, F>) -> SwapBuffersError {
        match err {
            x @ FrameError::NoSupportedPlaneFormat
            | x @ FrameError::NoSupportedRendererFormat
            | x @ FrameError::PrimaryPlaneClaimFailed
            | x @ FrameError::NoFramebuffer => SwapBuffersError::ContextLost(Box::new(x)),
            x @ FrameError::NoFreeSlotsError | x @ FrameError::EmptyFrame => {
                SwapBuffersError::TemporaryFailure(Box::new(x))
            }
            FrameError::DrmError(err) => err.into(),
            FrameError::Allocator(err) => SwapBuffersError::ContextLost(Box::new(err)),
            FrameError::AsDmabufError(err) => SwapBuffersError::ContextLost(Box::new(err)),
            FrameError::FramebufferExport(err) => SwapBuffersError::ContextLost(Box::new(err)),
        }
    }
}

fn nvidia_drm_version() -> Option<(u32, u32, u32)> {
    let ver = std::fs::read_to_string("/sys/module/nvidia_drm/version").ok()?;
    let mut components = ver.trim().split('.');
    let major = u32::from_str(components.next()?).ok()?;
    let minor = u32::from_str(components.next()?).ok()?;
    let patch = u32::from_str(components.next()?).ok()?;
    Some((major, minor, patch))
}

#[test]
fn drm_compositor_is_send() {
    use std::marker::PhantomData;

    use crate::backend::drm::DrmDeviceFd;

    fn is_send<T: Send>() {
        let _ = PhantomData::<T>;
    }

    is_send::<DrmCompositor<GbmAllocator<DrmDeviceFd>, GbmFramebufferExporter<DrmDeviceFd>, (), DrmDeviceFd>>(
    );
}
