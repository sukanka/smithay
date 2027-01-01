use drm::control::Device as ControlDevice;
use drm::control::atomic::AtomicModeReq;
use drm::control::connector::Interface;
use drm::control::property::ValueType;
use drm::control::{
    AtomicCommitFlags, Mode, PageFlipFlags, PlaneType, connector, crtc, dumbbuffer::DumbBuffer, framebuffer,
    plane, property,
};

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
#[cfg(debug_assertions)]
use std::fmt;
use std::ops::RangeInclusive;
use std::os::unix::io::{AsFd, AsRawFd};
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, Ordering},
};

use crate::backend::drm::color::{
    self, Colorspace, ConnectorColorState, HdmiColorFormat, HdmiLink, HdmiVsifMetadata,
};
use crate::backend::drm::error::{AccessError, atomic_test_error};
use crate::utils::{Coordinate, Rectangle, Transform};
use crate::{
    backend::{
        allocator::format::{get_bpp, get_depth},
        drm::{
            DrmDeviceFd,
            device::DrmDeviceInternal,
            device::atomic::{HDMI_BPC, HDMI_FORMAT, HdmiLinkValues, PropMapping, map_props},
            error::Error,
            plane_type,
        },
    },
    utils::DevPath,
};

use tracing::{debug, info, info_span, instrument, trace, warn};

use super::{PlaneConfig, PlaneState, VrrSupport};

/// A VSIF blob shared by pending and committed states. It remains valid until the last
/// state releases it, including across failed tests/commits, VT switches and surface drop.
#[derive(Debug)]
struct HdmiVsifBlob {
    fd: DrmDeviceFd,
    id: u64,
}

impl HdmiVsifBlob {
    fn new(fd: &DrmDeviceFd, metadata: HdmiVsifMetadata) -> Result<Arc<Self>, Error> {
        let mut bytes = metadata.as_bytes().to_vec();
        let blob = drm_ffi::mode::create_property_blob(fd.as_fd(), &mut bytes).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Failed to create HDMI VSIF property blob",
                dev: fd.dev_path(),
                source,
            })
        })?;
        Ok(Arc::new(Self {
            fd: fd.clone(),
            id: u64::from(blob.blob_id),
        }))
    }
}

impl Drop for HdmiVsifBlob {
    fn drop(&mut self) {
        if let Err(err) = self.fd.destroy_property_blob(self.id) {
            warn!("Failed to destroy HDMI VSIF property blob: {}", err);
        }
    }
}

/// Connector color state resolved against the actual properties of the surface's connectors,
/// ready to be put into an atomic request.
///
/// The `Colorspace` property is an enum property, so the requested [`Colorspace`] is resolved
/// to its raw value by name, per connector, when the state is staged. HDR metadata is carried
/// as an already-created property blob.
#[derive(Debug, Clone)]
pub struct ResolvedColorState {
    /// A failed reprobe must not let a later request reuse old connector enum IDs.
    needs_refresh: bool,
    /// Raw value of the requested colorspace per connector. Connectors without a
    /// `Colorspace` property (only permitted for [`Colorspace::Default`]) are absent.
    colorspace_values: HashMap<connector::Handle, u64>,
    /// Only explicit requests have entries. Restores depend on what actually committed.
    hdmi_links: HashMap<connector::Handle, HdmiLinkValues>,
    /// The `HDR_OUTPUT_METADATA` blob; `Blob(0)` when no metadata is signalled.
    hdr_blob: property::Value<'static>,
    /// Owned `NV_HDMI_VSIF_METADATA` blob; absent means clear the property.
    hdmi_vsif_blob: Option<Arc<HdmiVsifBlob>>,
    /// The raw `max bpc` value, if one should be set.
    max_bpc: Option<u64>,
}

impl Default for ResolvedColorState {
    fn default() -> Self {
        ResolvedColorState {
            needs_refresh: false,
            colorspace_values: HashMap::new(),
            hdmi_links: HashMap::new(),
            hdr_blob: property::Value::Blob(0),
            hdmi_vsif_blob: None,
            max_bpc: None,
        }
    }
}

impl ResolvedColorState {
    fn hdmi_vsif_value(&self) -> property::Value<'static> {
        property::Value::Blob(self.hdmi_vsif_blob.as_ref().map_or(0, |blob| blob.id))
    }
}

#[derive(Debug, Clone)]
pub struct State {
    pub active: bool,
    pub mode: Mode,
    pub blob: property::Value<'static>,
    pub vrr: bool,
    pub connectors: HashSet<connector::Handle>,
    pub color_state: ConnectorColorState,
    pub resolved_color: ResolvedColorState,
}

impl PartialEq for State {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // A hardware snapshot can still have an owned link awaiting restoration even
        // when it has no staged HdmiLink. Blob IDs are irrelevant to this comparison.
        self.active == other.active
            && self.mode == other.mode
            && self.vrr == other.vrr
            && self.connectors == other.connectors
            && self.color_state == other.color_state
            && self.resolved_color.needs_refresh == other.resolved_color.needs_refresh
            && self.resolved_color.hdmi_links == other.resolved_color.hdmi_links
    }
}

fn read_crtc_flags(
    properties: impl IntoIterator<Item = (property::Handle, property::RawValue)>,
    active_prop: Option<property::Handle>,
    vrr_prop: Option<property::Handle>,
) -> (Option<bool>, Option<bool>) {
    let mut active = None;
    let mut vrr = None;
    for (id, value) in properties {
        if Some(id) == active_prop {
            active = property::ValueType::Boolean.convert_value(value).as_boolean();
        }
        if Some(id) == vrr_prop {
            vrr = property::ValueType::Boolean.convert_value(value).as_boolean();
        }
    }
    (active, vrr)
}

impl State {
    fn current_state<A: DevPath + ControlDevice>(
        fd: &A,
        crtc: crtc::Handle,
        prop_mapping: &mut PropMapping,
    ) -> Result<Self, Error> {
        let crtc_info = fd.get_crtc(crtc).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading crtc info",
                dev: fd.dev_path(),
                source,
            })
        })?;

        // If we have no current mode, we create a fake one, which will not match (and thus gets overridden on the commit below).
        // A better fix would probably be making mode an `Option`, but that would mean
        // we need to be sure, we require a mode to always be set without relying on the compiler.
        // So we cheat, because it works and is easier to handle later.
        let current_mode = crtc_info.mode().unwrap_or_else(|| unsafe { std::mem::zeroed() });
        let current_blob = match crtc_info.mode() {
            Some(mode) => fd.create_property_blob(&mode).map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Failed to create Property Blob for mode",
                    dev: fd.dev_path(),
                    source,
                })
            })?,
            None => property::Value::Unknown(0),
        };

        let res_handles = fd.resource_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading drm resources",
                dev: fd.dev_path(),
                source,
            })
        })?;

        // the current set of connectors are those, that already have the correct `CRTC_ID` set.
        // so we collect them for `current_state` and set the user-given once in `pending_state`.
        //
        // If they don't match, `commit_pending` will return true and they will be changed on the next `commit`.
        let mut current_connectors = HashSet::new();
        let mut resolved_color = ResolvedColorState::default();
        // make sure the mapping is up to date
        map_props(fd, res_handles.connectors(), &mut prop_mapping.connectors)?;
        for conn in res_handles.connectors() {
            let crtc_prop = prop_mapping.conn_prop_handle(*conn, "CRTC_ID")?;
            let owned = prop_mapping.hdmi_link_originals.contains_key(conn);
            let props = match fd.get_properties(*conn) {
                Ok(props) => props,
                Err(_) if !owned => continue,
                // Losing a managed connector here would skip its restore on detach.
                Err(source) => {
                    return Err(Error::Access(AccessError {
                        errmsg: "Failed to read managed HDMI connector",
                        dev: fd.dev_path(),
                        source,
                    }));
                }
            };
            let (ids, values) = props.as_props_and_values();
            let raw = |prop| {
                ids.iter()
                    .zip(values)
                    .find_map(|(&id, &val)| (id == prop).then_some(val))
            };
            if raw(crtc_prop) != Some(u64::from(property::Value::CRTC(Some(crtc)))) {
                continue;
            }
            // Only a common readback can confirm the previously accepted cap on a cloned output.
            let bpc = prop_mapping.conn_prop_handle(*conn, "max bpc").ok().and_then(raw);
            if current_connectors.is_empty() {
                resolved_color.max_bpc = bpc;
            } else if resolved_color.max_bpc != bpc {
                resolved_color.max_bpc = None;
            }
            current_connectors.insert(*conn);
            // A foreign non-Auto pair must survive ordinary SDR commits.
            if owned {
                let link = read_hdmi_link(prop_mapping, *conn, ids, values)?;
                resolved_color.hdmi_links.insert(*conn, link);
            }
        }

        // Get the current active (dpms) state and vrr state of the CRTC
        //
        // Changing a CRTC to active might require a modeset
        let mut active = None;
        let mut vrr = None;
        if let Ok(props) = fd.get_properties(crtc) {
            let active_prop = prop_mapping.crtcs.get(&crtc).and_then(|m| m.get("ACTIVE"));
            let vrr_prop = prop_mapping.crtcs.get(&crtc).and_then(|m| m.get("VRR_ENABLED"));
            let (ids, vals) = props.as_props_and_values();
            // Both flags belong to the hardware snapshot. Stopping at the first
            // one reports an enabled VRR output as disabled (or an active CRTC
            // as inactive), forcing an unnecessary modeset on the next frame.
            (active, vrr) = read_crtc_flags(
                ids.iter().copied().zip(vals.iter().copied()),
                active_prop.copied(),
                vrr_prop.copied(),
            );
        }

        // Read back the current color state of the connectors, so that e.g. HDR signalling
        // left enabled by a previous KMS client is known and gets reset on our next commit.
        // Keep unmanaged `max bpc` as None. Only reset_state can confirm a previous request.
        let mut color_state = ConnectorColorState::default();
        for conn in &current_connectors {
            let Ok(props) = fd.get_properties(*conn) else {
                continue;
            };
            for (prop, raw) in props {
                let Ok(info) = fd.get_property(prop) else { continue };
                match info.name().to_str() {
                    Ok("Colorspace") => {
                        if color_state.colorspace != Colorspace::Default {
                            continue;
                        }
                        if let property::ValueType::Enum(values) = info.value_type() {
                            let (_, enums) = values.values();
                            // `Default` is a kernel uapi constant (DRM_MODE_COLORIMETRY_DEFAULT == 0),
                            // anything else we can't match by name is some foreign colorimetry.
                            color_state.colorspace = enums
                                .iter()
                                .find(|e| e.value() == raw)
                                .and_then(|e| e.name().to_str().ok())
                                .and_then(Colorspace::from_kernel_name)
                                .unwrap_or(if raw == 0 {
                                    Colorspace::Default
                                } else {
                                    Colorspace::Unknown
                                });
                        }
                    }
                    Ok("HDR_OUTPUT_METADATA") => {
                        if raw == 0 || color_state.hdr_metadata.is_some() {
                            continue;
                        }
                        match fd.get_property_blob(raw) {
                            Ok(data) => {
                                color_state.hdr_metadata = color::ffi::HdrOutputMetadata::parse(&data);
                                if color_state.hdr_metadata.is_none() {
                                    warn!(
                                        ?conn,
                                        "Failed to parse current HDR_OUTPUT_METADATA blob, assuming none"
                                    );
                                }
                            }
                            Err(err) => {
                                warn!(?conn, "Failed to read current HDR_OUTPUT_METADATA blob: {}", err)
                            }
                        }
                    }
                    Ok("NV_HDMI_VSIF_METADATA") => {
                        if raw == 0 || color_state.hdmi_vsif.is_some() {
                            continue;
                        }
                        match fd.get_property_blob(raw) {
                            Ok(data) => {
                                color_state.hdmi_vsif = HdmiVsifMetadata::new(&data);
                                if color_state.hdmi_vsif.is_none() {
                                    warn!(?conn, "Failed to parse current NV_HDMI_VSIF_METADATA blob");
                                }
                            }
                            Err(err) => {
                                warn!(
                                    ?conn,
                                    "Failed to read current NV_HDMI_VSIF_METADATA blob: {}", err
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        Ok(State {
            // If we don't know the active state we just assume off.
            // This is highly unlikely, but having a false negative should do no harm.
            active: active.unwrap_or(false),
            mode: current_mode,
            blob: current_blob,
            // If we don't know the VRR state, the driver doesn't support the property
            vrr: vrr.unwrap_or(false),
            connectors: current_connectors,
            color_state,
            // We don't own any metadata blobs read back from the kernel.
            resolved_color,
        })
    }

    fn retain_color_requests(&mut self, current: &Self) {
        if self.connectors != current.connectors {
            return;
        }
        if self.resolved_color.hdmi_links == current.resolved_color.hdmi_links {
            self.color_state.hdmi_link = current.color_state.hdmi_link;
        }
        self.color_state.max_bpc = current
            .color_state
            .max_bpc
            .filter(|&bpc| self.resolved_color.max_bpc == Some(u64::from(bpc)));
    }

    fn resolve_color_for(
        &self,
        enum_value: impl FnMut(property::Handle, &str) -> Result<Option<u64>, Error>,
        mapping: &PropMapping,
        connectors: &HashSet<connector::Handle>,
    ) -> Result<ResolvedColorState, Error> {
        resolve_color_state(
            enum_value,
            mapping,
            &self.color_state,
            self.resolved_color.hdr_blob,
            self.resolved_color.hdmi_vsif_blob.clone(),
            connectors.iter().copied(),
        )
    }

    fn color_for_request(
        &self,
        mapping: &PropMapping,
        enum_value: impl FnMut(property::Handle, &str) -> Result<Option<u64>, Error>,
    ) -> Result<Cow<'_, ResolvedColorState>, Error> {
        if self.resolved_color.needs_refresh {
            self.resolve_color_for(enum_value, mapping, &self.connectors)
                .map(Cow::Owned)
        } else {
            Ok(Cow::Borrowed(&self.resolved_color))
        }
    }

    fn clear(&mut self) {
        self.mode = unsafe { std::mem::zeroed() };
        self.blob = property::Value::Unknown(0);
        self.connectors.clear();
        self.active = false;
        self.vrr = false;
        self.color_state = ConnectorColorState::default();
        self.resolved_color = ResolvedColorState::default();
    }
}

// Preparing a request must not take ownership or forget an original, even after a
// successful TEST_ONLY. Publish this snapshot only when the real commit succeeds.
fn hdmi_link_originals_after_commit(
    mapping: &PropMapping,
    current: &State,
    pending: &State,
    mut read: impl FnMut(connector::Handle) -> Result<HdmiLinkValues, Error>,
) -> Result<HashMap<connector::Handle, HdmiLinkValues>, Error> {
    let mut originals = mapping.hdmi_link_originals.clone();
    for &conn in current.connectors.union(&pending.connectors) {
        if pending.resolved_color.hdmi_links.contains_key(&conn) {
            if let std::collections::hash_map::Entry::Vacant(entry) = originals.entry(conn) {
                entry.insert(read(conn)?);
            }
        } else {
            originals.remove(&conn);
        }
    }
    Ok(originals)
}

fn read_hdmi_link(
    mapping: &PropMapping,
    conn: connector::Handle,
    ids: &[property::Handle],
    values: &[property::RawValue],
) -> Result<HdmiLinkValues, Error> {
    let (format, bpc) = mapping.hdmi_link_handles(conn)?;
    let raw = |prop, name| {
        ids.iter()
            .zip(values)
            .find_map(|(&id, &value)| (id == prop).then_some(value))
            .ok_or(Error::UnknownProperty {
                handle: conn.into(),
                name,
            })
    };
    Ok(HdmiLinkValues {
        format: raw(format, HDMI_FORMAT)?,
        bpc: raw(bpc, HDMI_BPC)?,
    })
}

fn commit_test_error(
    crtc: crtc::Handle,
    dev: Option<std::path::PathBuf>,
    color_changed: bool,
    source: std::io::Error,
) -> Error {
    let errmsg = "Error testing screen configuration before commit";
    // The final TEST_ONLY can reject a transition that passed the earlier color test.
    // Preserve EINVAL for the same recovery path as a rejected real commit.
    if color_changed && source.kind() == std::io::ErrorKind::InvalidInput {
        Error::Access(AccessError { errmsg, dev, source })
    } else {
        atomic_test_error(crtc, dev, errmsg, source)
    }
}

fn connector_enum_value(
    fd: &(impl DevPath + ControlDevice),
    prop: property::Handle,
    name: &str,
) -> Result<Option<u64>, Error> {
    let info = fd.get_property(prop).map_err(|source| AccessError {
        errmsg: "Failed to query connector enum property",
        dev: fd.dev_path(),
        source,
    })?;
    let ValueType::Enum(values) = info.value_type() else {
        return Ok(None);
    };
    let (_, entries) = values.values();
    Ok(entries
        .iter()
        .find(|e| e.name().to_bytes() == name.as_bytes())
        .map(|e| e.value()))
}

/// Resolves the given color state against the actual properties of `connectors`.
///
/// Fails with [`Error::UnknownProperty`] if the state requests something a connector has no
/// property for (a non-default colorspace, HDR metadata, HDMI VSIF, HDMI link or `max bpc`). Connectors
/// missing a property that isn't actively used are simply skipped, so plain SDR state
/// resolves successfully on any connector.
fn resolve_color_state(
    mut enum_value: impl FnMut(property::Handle, &str) -> Result<Option<u64>, Error>,
    prop_mapping: &PropMapping,
    color_state: &ConnectorColorState,
    hdr_blob: property::Value<'static>,
    hdmi_vsif_blob: Option<Arc<HdmiVsifBlob>>,
    connectors: impl IntoIterator<Item = connector::Handle>,
) -> Result<ResolvedColorState, Error> {
    let mut resolved = ResolvedColorState {
        hdr_blob,
        hdmi_vsif_blob,
        max_bpc: color_state.max_bpc.map(u64::from),
        ..Default::default()
    };

    // `Colorspace::Unknown` is a readback-only value and cannot be requested.
    let colorspace_name = color_state.colorspace.kernel_name();

    for conn in connectors {
        let value = match (prop_mapping.conn_prop_handle(conn, "Colorspace"), colorspace_name) {
            (Ok(prop), Some(name)) => enum_value(prop, name)?,
            _ => None,
        };
        match value {
            Some(value) => {
                resolved.colorspace_values.insert(conn, value);
            }
            None if color_state.colorspace == Colorspace::Default => {}
            None => {
                return Err(Error::UnknownProperty {
                    handle: conn.into(),
                    name: "Colorspace",
                });
            }
        }

        if let Some(HdmiLink { format, bpc }) = color_state.hdmi_link {
            let (format_prop, bpc_prop) = prop_mapping.hdmi_link_handles(conn)?;
            let format_name = match format {
                HdmiColorFormat::Rgb => "RGB",
            };
            let unsupported = |name| Error::UnknownProperty {
                handle: conn.into(),
                name,
            };
            let format = enum_value(format_prop, format_name)?.ok_or_else(|| unsupported(HDMI_FORMAT))?;
            let bpc = enum_value(bpc_prop, &bpc.to_string())?.ok_or_else(|| unsupported(HDMI_BPC))?;
            resolved.hdmi_links.insert(conn, HdmiLinkValues { format, bpc });
        }

        if color_state.hdr_metadata.is_some()
            && prop_mapping
                .conn_prop_handle(conn, "HDR_OUTPUT_METADATA")
                .is_err()
        {
            return Err(Error::UnknownProperty {
                handle: conn.into(),
                name: "HDR_OUTPUT_METADATA",
            });
        }

        if color_state.max_bpc.is_some() && prop_mapping.conn_prop_handle(conn, "max bpc").is_err() {
            return Err(Error::UnknownProperty {
                handle: conn.into(),
                name: "max bpc",
            });
        }

        if color_state.hdmi_vsif.is_some()
            && prop_mapping
                .conn_prop_handle(conn, "NV_HDMI_VSIF_METADATA")
                .is_err()
        {
            return Err(Error::UnknownProperty {
                handle: conn.into(),
                name: "NV_HDMI_VSIF_METADATA",
            });
        }
    }

    Ok(resolved)
}

#[derive(Debug)]
pub struct AtomicDrmSurface {
    pub(in crate::backend::drm) fd: Arc<DrmDeviceInternal>,
    pub(super) active: Arc<AtomicBool>,
    crtc: crtc::Handle,
    plane: plane::Handle,
    used_planes: Mutex<HashSet<plane::Handle>>,
    prop_mapping: Arc<RwLock<PropMapping>>,
    state: RwLock<State>,
    pending: RwLock<State>,
    pub(super) span: tracing::Span,
    supports_async_page_flips: bool,
}

impl AtomicDrmSurface {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fd: Arc<DrmDeviceInternal>,
        active: Arc<AtomicBool>,
        crtc: crtc::Handle,
        plane: plane::Handle,
        prop_mapping: Arc<RwLock<PropMapping>>,
        mode: Mode,
        connectors: &[connector::Handle],
        supports_async_page_flips: bool,
    ) -> Result<Self, Error> {
        let span = info_span!("drm_atomic", crtc = ?crtc);
        let _guard = span.enter();
        info!(
            "Initializing drm surface ({:?}:{:?}) with mode {:?} and connectors {:?}",
            crtc, plane, mode, connectors
        );

        let state = State::current_state(&*fd, crtc, &mut prop_mapping.write().unwrap())?;
        let blob = fd.create_property_blob(&mode).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Failed to create Property Blob for mode",
                dev: fd.dev_path(),
                source,
            })
        })?;
        // Resolve the default (SDR) color state, so the first commit resets any color
        // signalling a previous KMS client might have left on the connectors.
        let color_state = ConnectorColorState::default();
        let resolved_color = resolve_color_state(
            |prop, name| connector_enum_value(&*fd, prop, name),
            &prop_mapping.read().unwrap(),
            &color_state,
            property::Value::Blob(0),
            None,
            connectors.iter().copied(),
        )?;
        let pending = State {
            active: true,
            mode,
            blob,
            vrr: false,
            connectors: connectors.iter().copied().collect(),
            color_state,
            resolved_color,
        };

        drop(_guard);

        let surface = AtomicDrmSurface {
            fd,
            active,
            crtc,
            plane,
            used_planes: Mutex::new(HashSet::new()),
            prop_mapping,
            state: RwLock::new(state),
            pending: RwLock::new(pending),
            span,
            supports_async_page_flips,
        };

        Ok(surface)
    }

    // we need a framebuffer to do test commits, which we use to verify our pending state.
    // here we create a dumbbuffer for that purpose.
    #[profiling::function]
    fn create_test_buffer(&self, size: (u16, u16), plane: plane::Handle) -> Result<TestBuffer, Error> {
        let (w, h) = size;
        let needs_alpha = plane_type(&*self.fd, plane)? != PlaneType::Primary;
        let format = if needs_alpha {
            crate::backend::allocator::Fourcc::Argb8888
        } else {
            crate::backend::allocator::Fourcc::Xrgb8888
        };

        let db = self
            .fd
            .create_dumb_buffer((w as u32, h as u32), format, get_bpp(format).unwrap() as u32)
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Failed to create dumb buffer",
                    dev: self.fd.dev_path(),
                    source,
                })
            })?;
        let fb_result = self
            .fd
            .add_framebuffer(
                &db,
                get_depth(format).unwrap() as u32,
                get_bpp(format).unwrap() as u32,
            )
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Failed to create framebuffer",
                    dev: self.fd.dev_path(),
                    source,
                })
            });

        match fb_result {
            Ok(fb) => Ok(TestBuffer {
                fd: self.fd.clone(),
                db,
                fb,
            }),
            Err(err) => {
                let _ = self.fd.destroy_dumb_buffer(db);
                Err(err)
            }
        }
    }

    fn enum_values(&self) -> impl FnMut(property::Handle, &str) -> Result<Option<u64>, Error> + '_ {
        |prop, name| connector_enum_value(&*self.fd, prop, name)
    }

    pub fn current_connectors(&self) -> HashSet<connector::Handle> {
        self.state.read().unwrap().connectors.clone()
    }

    pub fn pending_connectors(&self) -> HashSet<connector::Handle> {
        self.pending.read().unwrap().connectors.clone()
    }

    pub fn current_mode(&self) -> Mode {
        self.state.read().unwrap().mode
    }

    pub fn pending_mode(&self) -> Mode {
        self.pending.read().unwrap().mode
    }

    fn ensure_props_known(&self, conns: &[connector::Handle]) -> Result<(), Error> {
        let mapping_exists = {
            let prop_mapping = self.prop_mapping.read().unwrap();
            conns
                .iter()
                .all(|conn| prop_mapping.connectors.contains_key(conn))
        };
        if !mapping_exists {
            map_props(
                &*self.fd,
                self.fd
                    .resource_handles()
                    .map_err(|source| {
                        Error::Access(AccessError {
                            errmsg: "Error loading connector info",
                            dev: self.fd.dev_path(),
                            source,
                        })
                    })?
                    .connectors(),
                &mut self.prop_mapping.write().unwrap().connectors,
            )?;
        }
        Ok(())
    }

    #[instrument(parent = &self.span, skip(self))]
    pub fn add_connector(&self, conn: connector::Handle) -> Result<(), Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        self.ensure_props_known(&[conn])?;
        let info = self.fd.get_connector(conn, false).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading connector info",
                dev: self.fd.dev_path(),
                source,
            })
        })?;

        let current = self.state.read().unwrap();
        let mut pending = self.pending.write().unwrap();

        // check if the connector can handle the current mode
        if info.modes().contains(&pending.mode) {
            let test_buffer = self.create_test_buffer(pending.mode.size(), self.plane)?;

            // check if config is supported
            let prop_mapping = self.prop_mapping.read().unwrap();
            let plane_state = PlaneState {
                handle: self.plane,
                config: Some(PlaneConfig {
                    src: Rectangle::from_size(pending.mode.size().into()).to_f64(),
                    dst: Rectangle::from_size(
                        (pending.mode.size().0 as i32, pending.mode.size().1 as i32).into(),
                    ),
                    transform: Transform::Normal,
                    alpha: 1.0,
                    damage_clips: None,
                    fb: test_buffer.fb,
                    fence: None,
                    color_pipeline: None,
                }),
            };

            let mut connectors = pending.connectors.clone();
            connectors.insert(conn);

            // resolve the pending color state for the new connector as well
            let resolved_color = pending.resolve_color_for(self.enum_values(), &prop_mapping, &connectors)?;

            let req = AtomicRequest::build_request(
                &prop_mapping,
                self.crtc,
                Some(pending.blob),
                pending.vrr,
                Some(&resolved_color),
                &connectors,
                current.connectors.difference(&connectors),
                [&plane_state],
            )?;
            self.fd
                .atomic_commit(
                    AtomicCommitFlags::ALLOW_MODESET | AtomicCommitFlags::TEST_ONLY,
                    req.build()?,
                )
                .map_err(|source| {
                    atomic_test_error(
                        self.crtc,
                        self.fd.dev_path(),
                        "Error testing added connector",
                        source,
                    )
                })?;

            // seems to be, lets add the connector
            pending.connectors.insert(conn);
            pending.resolved_color = resolved_color;

            Ok(())
        } else {
            Err(Error::ModeNotSuitable(pending.mode))
        }
    }

    #[instrument(parent = &self.span, skip(self))]
    pub fn remove_connector(&self, conn: connector::Handle) -> Result<(), Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let current = self.state.read().unwrap();
        let mut pending = self.pending.write().unwrap();

        // the test would also prevent this, but the error message is far less helpful
        if pending.connectors.contains(&conn) && pending.connectors.len() == 1 {
            return Err(Error::SurfaceWithoutConnectors(self.crtc));
        }

        // check if new config is supported (should be)
        let test_buffer = self.create_test_buffer(pending.mode.size(), self.plane)?;

        let prop_mapping = self.prop_mapping.read().unwrap();
        let plane_state = PlaneState {
            handle: self.plane,
            config: Some(PlaneConfig {
                src: Rectangle::from_size(pending.mode.size().into()).to_f64(),
                dst: Rectangle::from_size(
                    (pending.mode.size().0 as i32, pending.mode.size().1 as i32).into(),
                ),
                transform: Transform::Normal,
                alpha: 1.0,
                damage_clips: None,
                fb: test_buffer.fb,
                fence: None,
                color_pipeline: None,
            }),
        };

        let mut connectors = pending.connectors.clone();
        connectors.remove(&conn);
        let resolved_color = pending.resolve_color_for(self.enum_values(), &prop_mapping, &connectors)?;
        let req = AtomicRequest::build_request(
            &prop_mapping,
            self.crtc,
            Some(pending.blob),
            pending.vrr,
            Some(&resolved_color),
            &connectors,
            current.connectors.difference(&connectors),
            [&plane_state],
        )?;
        self.fd
            .atomic_commit(
                AtomicCommitFlags::ALLOW_MODESET | AtomicCommitFlags::TEST_ONLY,
                req.build()?,
            )
            .map_err(|source| {
                atomic_test_error(
                    self.crtc,
                    self.fd.dev_path(),
                    "Error testing removed connector",
                    source,
                )
            })?;

        // seems to be, lets remove the connector
        pending.connectors = connectors;
        pending.resolved_color = resolved_color;

        Ok(())
    }

    #[instrument(parent = &self.span, skip(self))]
    pub fn set_connectors(&self, connectors: &[connector::Handle]) -> Result<(), Error> {
        // the test would also prevent this, but the error message is far less helpful
        if connectors.is_empty() {
            return Err(Error::SurfaceWithoutConnectors(self.crtc));
        }

        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let current = self.state.read().unwrap();
        let mut pending = self.pending.write().unwrap();

        self.ensure_props_known(connectors)?;
        let conns = connectors.iter().cloned().collect::<HashSet<_>>();
        let removed = current.connectors.difference(&conns);

        let test_buffer = self.create_test_buffer(pending.mode.size(), self.plane)?;

        let prop_mapping = self.prop_mapping.read().unwrap();
        let plane_state = PlaneState {
            handle: self.plane,
            config: Some(PlaneConfig {
                src: Rectangle::from_size(pending.mode.size().into()).to_f64(),
                dst: Rectangle::from_size(
                    (pending.mode.size().0 as i32, pending.mode.size().1 as i32).into(),
                ),
                transform: Transform::Normal,
                alpha: 1.0,
                damage_clips: None,
                fb: test_buffer.fb,
                fence: None,
                color_pipeline: None,
            }),
        };
        // re-resolve the pending color state for the new connector set
        let resolved_color = pending.resolve_color_for(self.enum_values(), &prop_mapping, &conns)?;

        let req = AtomicRequest::build_request(
            &prop_mapping,
            self.crtc,
            Some(pending.blob),
            pending.vrr,
            Some(&resolved_color),
            &conns,
            removed,
            [&plane_state],
        )?;

        self.fd
            .atomic_commit(
                AtomicCommitFlags::ALLOW_MODESET | AtomicCommitFlags::TEST_ONLY,
                req.build()?,
            )
            .map_err(|source| {
                atomic_test_error(
                    self.crtc,
                    self.fd.dev_path(),
                    "Error testing connector set",
                    source,
                )
            })?;

        pending.connectors = conns;
        pending.resolved_color = resolved_color;

        Ok(())
    }

    #[instrument(level = "debug", parent = &self.span, skip(self))]
    pub fn use_mode(&self, mode: Mode) -> Result<(), Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let current = self.state.read().unwrap();
        let mut pending = self.pending.write().unwrap();

        let prop_mapping = self.prop_mapping.read().unwrap();
        let color = pending.color_for_request(&prop_mapping, self.enum_values())?;

        // check if new config is supported
        let new_blob = self.fd.create_property_blob(&mode).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Failed to create Property Blob for mode",
                dev: self.fd.dev_path(),
                source,
            })
        })?;

        let test_buffer = self.create_test_buffer(mode.size(), self.plane)?;

        let plane_state = PlaneState {
            handle: self.plane,
            config: Some(PlaneConfig {
                src: Rectangle::from_size(mode.size().into()).to_f64(),
                dst: Rectangle::from_size((mode.size().0 as i32, mode.size().1 as i32).into()),
                transform: Transform::Normal,
                alpha: 1.0,
                damage_clips: None,
                fb: test_buffer.fb,
                fence: None,
                color_pipeline: None,
            }),
        };
        let req = AtomicRequest::build_request(
            &prop_mapping,
            self.crtc,
            Some(new_blob),
            pending.vrr,
            Some(&color),
            &pending.connectors,
            current.connectors.difference(&pending.connectors),
            [&plane_state],
        )?;
        if let Err(err) = self
            .fd
            .atomic_commit(
                AtomicCommitFlags::ALLOW_MODESET | AtomicCommitFlags::TEST_ONLY,
                req.build()?,
            )
            .map_err(|source| atomic_test_error(self.crtc, self.fd.dev_path(), "Error testing mode", source))
        {
            let _ = self.fd.destroy_property_blob(new_blob.into());
            return Err(err);
        }

        // seems to be, lets change the mode
        pending.mode = mode;
        pending.blob = new_blob;

        Ok(())
    }

    pub fn vrr_supported(&self, conn: connector::Handle) -> Result<VrrSupport, Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let props = self.prop_mapping.read().unwrap();
        if props.crtc_prop_handle(self.crtc, "VRR_ENABLED").is_err() {
            return Ok(VrrSupport::NotSupported);
        }

        if let Some(vrr_prop) = props
            .connectors
            .get(&conn)
            .and_then(|props| props.get("vrr_capable"))
        {
            for (prop, value) in self.fd.get_properties(conn).map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Error querying properties",
                    dev: self.fd.dev_path(),
                    source,
                })
            })? {
                if prop == *vrr_prop {
                    let interface = self
                        .fd
                        .get_connector(conn, false)
                        .map_err(|source| {
                            Error::Access(AccessError {
                                errmsg: "Error querying connector",
                                dev: self.fd.dev_path(),
                                source,
                            })
                        })?
                        .interface();

                    // see: https://gitlab.freedesktop.org/drm/amd/-/issues/2200#note_2159982
                    // Currently setting VRR for HDMI connectors will cause flickering despite not needing `ALLOW_MODESET`
                    // TODO: Once the kernel is fixed, do actual test commits with and without `ALLOW_MODESET`.
                    return Ok(
                        match ValueType::Boolean.convert_value(value).as_boolean().unwrap() {
                            true if interface == Interface::HDMIA || interface == Interface::HDMIB => {
                                VrrSupport::RequiresModeset
                            }
                            true => VrrSupport::Supported,
                            false => VrrSupport::NotSupported,
                        },
                    );
                }
            }
        }

        Ok(VrrSupport::NotSupported)
    }

    pub fn vrr_enabled(&self) -> bool {
        self.pending.read().unwrap().vrr
    }

    pub fn use_vrr(&self, value: bool) -> Result<(), Error> {
        let mut current = self.state.write().unwrap();
        let mut pending = self.pending.write().unwrap();
        if pending.vrr == value {
            return Ok(());
        }
        let prop_mapping = self.prop_mapping.read().unwrap();
        let color = pending.color_for_request(&prop_mapping, self.enum_values())?;

        if value && prop_mapping.crtc_prop_handle(self.crtc, "VRR_ENABLED").is_err() {
            return Err(Error::UnknownProperty {
                handle: self.crtc.into(),
                name: "VRR_ENABLED",
            });
        }

        let test_buffer = self.create_test_buffer(pending.mode.size(), self.plane)?;
        let plane_config = PlaneState {
            handle: self.plane,
            config: Some(PlaneConfig {
                src: Rectangle::from_size(pending.mode.size().into()).to_f64(),
                dst: Rectangle::from_size(
                    (pending.mode.size().0 as i32, pending.mode.size().1 as i32).into(),
                ),
                transform: Transform::Normal,
                alpha: 1.0,
                damage_clips: None,
                fb: test_buffer.fb,
                fence: None,
                color_pipeline: None,
            }),
        };

        let req = AtomicRequest::build_request(
            &prop_mapping,
            self.crtc,
            Some(pending.blob),
            value,
            Some(&color),
            &pending.connectors,
            current.connectors.difference(&pending.connectors),
            [&plane_config],
        )?;

        if *current == *pending {
            // Try a non modesetting commit
            if self
                .fd
                .atomic_commit(AtomicCommitFlags::TEST_ONLY, req.build()?)
                .is_ok()
            {
                pending.vrr = value;
                current.vrr = value;
                return Ok(());
            }
        }

        // Try a modeset commit
        self.fd
            .atomic_commit(
                AtomicCommitFlags::ALLOW_MODESET | AtomicCommitFlags::TEST_ONLY,
                req.build()?,
            )
            .map_err(|source| {
                atomic_test_error(self.crtc, self.fd.dev_path(), "Error testing VRR state", source)
            })?;

        pending.vrr = value;
        Ok(())
    }

    /// Returns the colorspaces supported by the given connector's `Colorspace` property.
    ///
    /// Contains at least [`Colorspace::Default`], which is also the only entry if the
    /// connector has no `Colorspace` property at all.
    pub fn supported_colorspaces(&self, conn: connector::Handle) -> Result<Vec<Colorspace>, Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let prop = match self
            .prop_mapping
            .read()
            .unwrap()
            .conn_prop_handle(conn, "Colorspace")
        {
            Ok(prop) => prop,
            Err(_) => return Ok(vec![Colorspace::Default]),
        };

        let info = self.fd.get_property(prop).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Failed to query Colorspace property",
                dev: self.fd.dev_path(),
                source,
            })
        })?;

        let mut supported = vec![Colorspace::Default];
        if let property::ValueType::Enum(values) = info.value_type() {
            let (_, enums) = values.values();
            supported.extend(
                enums
                    .iter()
                    .filter_map(|e| e.name().to_str().ok())
                    .filter_map(Colorspace::from_kernel_name)
                    .filter(|cs| *cs != Colorspace::Default),
            );
        }
        Ok(supported)
    }

    /// Returns whether the given connector supports the `HDR_OUTPUT_METADATA` property.
    pub fn hdr_metadata_supported(&self, conn: connector::Handle) -> Result<bool, Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        Ok(self
            .prop_mapping
            .read()
            .unwrap()
            .conn_prop_handle(conn, "HDR_OUTPUT_METADATA")
            .is_ok())
    }

    /// Returns whether the connector exposes NVIDIA's `NV_HDMI_VSIF_METADATA` property.
    pub fn hdmi_vsif_supported(&self, conn: connector::Handle) -> Result<bool, Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }
        Ok(self
            .prop_mapping
            .read()
            .unwrap()
            .conn_prop_handle(conn, "NV_HDMI_VSIF_METADATA")
            .is_ok())
    }

    /// Returns the valid range of the given connector's `max bpc` property, or `None` if the
    /// connector has no such property.
    pub fn max_bpc_range(&self, conn: connector::Handle) -> Result<Option<RangeInclusive<u32>>, Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let prop = match self
            .prop_mapping
            .read()
            .unwrap()
            .conn_prop_handle(conn, "max bpc")
        {
            Ok(prop) => prop,
            Err(_) => return Ok(None),
        };

        let info = self.fd.get_property(prop).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Failed to query max bpc property",
                dev: self.fd.dev_path(),
                source,
            })
        })?;

        Ok(match info.value_type() {
            property::ValueType::UnsignedRange(min, max) => Some(min as u32..=max as u32),
            _ => None,
        })
    }

    /// Returns the currently pending [`ConnectorColorState`].
    pub fn pending_color_state(&self) -> ConnectorColorState {
        self.pending.read().unwrap().color_state
    }

    /// Returns the currently active [`ConnectorColorState`].
    pub fn current_color_state(&self) -> ConnectorColorState {
        self.state.read().unwrap().color_state
    }

    /// Stages a new [`ConnectorColorState`] to be applied on the next commit.
    ///
    /// The state is validated with a `TEST_ONLY` commit, but only applied by the next
    /// [`commit`](Self::commit). Unlike VRR, color properties are never applied via
    /// [`page_flip`](Self::page_flip): some drivers treat e.g. a `Colorspace` change as
    /// requiring a full modeset and can misbehave badly (up to hanging the display pipe)
    /// when connector color properties are committed without complete CRTC/plane state.
    /// The kernel latches connector property values, so page flips after the commit keep
    /// the signalled state without re-emitting it.
    pub fn use_color_state(&self, color_state: ConnectorColorState) -> Result<(), Error> {
        self.use_color_state_impl(color_state, None)
    }

    pub fn use_color_state_with_planes(
        &self,
        color_state: ConnectorColorState,
        planes: &[PlaneState<'_>],
    ) -> Result<(), Error> {
        self.use_color_state_impl(color_state, Some(planes))
    }

    fn use_color_state_impl(
        &self,
        color_state: ConnectorColorState,
        supplied_planes: Option<&[PlaneState<'_>]>,
    ) -> Result<(), Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let current = self.state.read().unwrap();
        let mut pending = self.pending.write().unwrap();
        if pending.color_state == color_state {
            return Ok(());
        }

        let destroy_blob = |blob: property::Value<'static>| {
            if let property::Value::Blob(id) = blob {
                if id != 0 {
                    if let Err(err) = self.fd.destroy_property_blob(id) {
                        warn!("Failed to destroy HDR metadata property blob: {}", err);
                    }
                }
            }
        };

        // Create VSIF first so its RAII owner also handles a subsequent HDR creation error.
        let hdmi_vsif_blob = color_state
            .hdmi_vsif
            .map(|meta| HdmiVsifBlob::new(self.fd.device_fd(), meta))
            .transpose()?;
        let hdr_blob = match color_state.hdr_metadata {
            Some(meta) => self
                .fd
                .create_property_blob(&color::ffi::HdrOutputMetadata::from(meta))
                .map_err(|source| {
                    Error::Access(AccessError {
                        errmsg: "Failed to create HDR metadata property blob",
                        dev: self.fd.dev_path(),
                        source,
                    })
                })?,
            None => property::Value::Blob(0),
        };

        let prop_mapping = self.prop_mapping.read().unwrap();
        let resolved = match resolve_color_state(
            self.enum_values(),
            &prop_mapping,
            &color_state,
            hdr_blob,
            hdmi_vsif_blob,
            pending.connectors.iter().copied(),
        ) {
            Ok(resolved) => resolved,
            Err(err) => {
                destroy_blob(hdr_blob);
                return Err(err);
            }
        };

        let res = (|| {
            // Only the compatibility API needs a temporary 8-bit dumb buffer. Compositors
            // supply their actual format/modifier and all owned plane resets instead.
            let test_buffer;
            let test_plane;
            let planes = if let Some(planes) = supplied_planes {
                planes
            } else {
                test_buffer = self.create_test_buffer(pending.mode.size(), self.plane)?;
                test_plane = PlaneState {
                    handle: self.plane,
                    config: Some(PlaneConfig {
                        src: Rectangle::from_size(pending.mode.size().into()).to_f64(),
                        dst: Rectangle::from_size(
                            (pending.mode.size().0 as i32, pending.mode.size().1 as i32).into(),
                        ),
                        transform: Transform::Normal,
                        alpha: 1.0,
                        damage_clips: None,
                        fb: test_buffer.fb,
                        fence: None,
                        color_pipeline: None,
                    }),
                };
                std::slice::from_ref(&test_plane)
            };

            let req = color_state_test_request(
                &prop_mapping,
                self.crtc,
                self.plane,
                &current,
                &pending,
                &resolved,
                planes,
            )?;

            self.fd
                .atomic_commit(
                    AtomicCommitFlags::ALLOW_MODESET | AtomicCommitFlags::TEST_ONLY,
                    req.build()?,
                )
                .map_err(|source| {
                    if supplied_planes.is_some() {
                        Error::Access(AccessError {
                            errmsg: "Error testing connector color state with supplied planes",
                            dev: self.fd.dev_path(),
                            source,
                        })
                    } else {
                        atomic_test_error(
                            self.crtc,
                            self.fd.dev_path(),
                            "Error testing connector color state",
                            source,
                        )
                    }
                })
        })();

        if let Err(err) = res {
            destroy_blob(hdr_blob);
            return Err(err);
        }

        // Destroy a previously staged blob that was never committed. A committed blob
        // (referenced by the current state) is destroyed by `commit` once it is replaced.
        let old_blob = std::mem::replace(&mut pending.resolved_color.hdr_blob, property::Value::Blob(0));
        if old_blob != current.resolved_color.hdr_blob {
            destroy_blob(old_blob);
        }

        pending.color_state = color_state;
        pending.resolved_color = resolved;
        Ok(())
    }

    pub fn commit_pending(&self) -> bool {
        *self.state.read().unwrap() != *self.pending.read().unwrap()
    }

    #[instrument(level = "trace", parent = &self.span, skip(self, planes))]
    #[profiling::function]
    pub fn test_state<'a>(
        &self,
        planes: impl IntoIterator<Item = PlaneState<'a>>,
        allow_modeset: bool,
        async_commit: bool,
    ) -> Result<(), Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let current = self.state.read().unwrap();
        let pending = self.pending.read().unwrap();

        self.test_state_internal(planes, allow_modeset, async_commit, &current, &pending)
    }

    fn test_state_internal<'a>(
        &self,
        planes: impl IntoIterator<Item = PlaneState<'a>>,
        allow_modeset: bool,
        async_commit: bool,
        current: &'_ State,
        pending: &'_ State,
    ) -> Result<(), Error> {
        let planes = planes.into_iter().collect::<Vec<_>>();

        let current_conns = current.connectors.clone();
        let pending_conns = pending.connectors.clone();
        let removed = current_conns.difference(&pending_conns);
        let prop_mapping = self.prop_mapping.read().unwrap();

        // An async page flip may not change any property besides the plane framebuffer, and the
        // kernel compares blob properties by id. Our mode blob can differ from the one the kernel
        // holds without the mode itself differing (we never commit it when the CRTC already had
        // that mode, for example after a compositor restart or a session resume), which makes
        // every async test fail on MODE_ID. So test exactly what `page_flip` will send: no mode
        // blob and no connector state.
        let color;
        let req = if async_commit {
            AtomicRequest::build_request(
                &prop_mapping,
                self.crtc,
                None,
                current.vrr,
                None,
                [],
                [],
                &*planes,
            )?
        } else {
            color = pending.color_for_request(&prop_mapping, self.enum_values())?;
            AtomicRequest::build_request(
                &prop_mapping,
                self.crtc,
                Some(pending.blob),
                pending.vrr,
                Some(&color),
                &pending_conns,
                removed,
                &*planes,
            )?
        };

        let mut flags = AtomicCommitFlags::TEST_ONLY;
        if allow_modeset {
            flags |= AtomicCommitFlags::ALLOW_MODESET;
        }

        if async_commit {
            flags |= AtomicCommitFlags::PAGE_FLIP_ASYNC;
        }

        self.fd.atomic_commit(flags, req.build()?).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error testing state",
                dev: self.fd.dev_path(),
                source,
            })
        })
    }

    fn flip_flags(&self, value: PageFlipFlags) -> AtomicCommitFlags {
        let mut v = AtomicCommitFlags::empty();
        if value.contains(PageFlipFlags::EVENT) {
            v |= AtomicCommitFlags::PAGE_FLIP_EVENT;
        }
        if self.supports_async_page_flips && value.contains(PageFlipFlags::ASYNC) {
            v |= AtomicCommitFlags::PAGE_FLIP_ASYNC;
        }
        v
    }

    #[instrument(level = "trace", parent = &self.span, skip(self, planes))]
    #[profiling::function]
    pub fn commit<'a>(
        &self,
        planes: impl IntoIterator<Item = PlaneState<'a>>,
        flip_flags: super::PageFlipFlags,
    ) -> Result<(), Error> {
        let flip_flags = self.flip_flags(flip_flags);

        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let planes = planes.into_iter().collect::<Vec<_>>();
        let mut current = self.state.write().unwrap();
        let mut used_planes = self.used_planes.lock().unwrap();
        let mut pending = self.pending.write().unwrap();

        debug!(current = ?*current, pending = ?*pending, ?planes, "Preparing Commit",);

        // we need the differences to know, which connectors need to change properties
        let current_conns = current.connectors.clone();
        let pending_conns = pending.connectors.clone();
        let removed = current_conns.difference(&pending_conns);

        for conn in removed.clone() {
            if let Ok(info) = self.fd.get_connector(*conn, false) {
                info!("Removing connector: {:?}", info.interface());
            } else {
                info!("Removing unknown connector");
            }
        }

        for conn in &pending_conns {
            if let Ok(info) = self.fd.get_connector(*conn, false) {
                info!("Adding connector: {:?}", info.interface());
            } else {
                info!("Adding unknown connector");
            }
        }

        if current.mode != pending.mode {
            info!("Setting new mode: {:?}", pending.mode.name());
        }

        trace!("Testing screen config");

        // Keep ownership changes serialized with device resets and other modesets.
        let mut prop_mapping = self.prop_mapping.write().unwrap();
        if let Cow::Owned(color) = pending.color_for_request(&prop_mapping, self.enum_values())? {
            pending.resolved_color = color;
        }
        let originals = hdmi_link_originals_after_commit(&prop_mapping, &current, &pending, |conn| {
            let props = self.fd.get_properties(conn).map_err(|source| AccessError {
                errmsg: "Failed to read HDMI link properties",
                dev: self.fd.dev_path(),
                source,
            })?;
            let (ids, values) = props.as_props_and_values();
            read_hdmi_link(&prop_mapping, conn, ids, values)
        })?;
        let req = AtomicRequest::build_request(
            &prop_mapping,
            self.crtc,
            Some(pending.blob),
            pending.vrr,
            Some(&pending.resolved_color),
            &pending_conns,
            removed,
            &*planes,
        )?;
        if let Err(err) = self.fd.atomic_commit(
            AtomicCommitFlags::ALLOW_MODESET | AtomicCommitFlags::TEST_ONLY,
            req.build()?,
        ) {
            warn!("New screen configuration invalid!:\n\t{:?}\n\t{}\n", req, err);
            return Err(commit_test_error(
                self.crtc,
                self.fd.dev_path(),
                current.color_state != pending.color_state,
                err,
            ));
        }

        debug!("Setting screen: {:?}", req);
        let result = self
            .fd
            .atomic_commit(
                if flip_flags.contains(AtomicCommitFlags::PAGE_FLIP_EVENT) {
                    // on the atomic api we can modeset and trigger a page_flip event on the same call!
                    flip_flags | AtomicCommitFlags::ALLOW_MODESET
                    // we also *should* not need to wait for completion, like with `set_crtc`,
                    // because we have tested this exact commit already, so we do not expect any errors later down the line.
                    //
                    // but there is always an exception and `amdgpu` can fail in interesting ways with this flag set...
                    // https://gitlab.freedesktop.org/drm/amd/-/issues?scope=all&utf8=%E2%9C%93&state=opened&search=drm_atomic_helper_wait_for_flip_done
                    //
                    // so we skip this flag:
                    // AtomicCommitFlags::Nonblock,
                } else {
                    AtomicCommitFlags::ALLOW_MODESET
                },
                req.build()?,
            )
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Error setting crtc",
                    dev: self.fd.dev_path(),
                    source,
                })
            });

        if result.is_ok() {
            prop_mapping.hdmi_link_originals = originals;
            drop(prop_mapping);
            // A successful test can still be followed by a failed modeset. Keep the
            // current mode and HDR blobs valid until the link change actually commits.
            if current.mode != pending.mode {
                if let Err(err) = self.fd.destroy_property_blob(current.blob.into()) {
                    warn!("Failed to destroy old mode property blob: {}", err);
                }
            }
            if current.resolved_color.hdr_blob != pending.resolved_color.hdr_blob {
                if let property::Value::Blob(id) = current.resolved_color.hdr_blob {
                    if id != 0 {
                        if let Err(err) = self.fd.destroy_property_blob(id) {
                            warn!("Failed to destroy old HDR metadata property blob: {}", err);
                        }
                    }
                }
            }
            *current = pending.clone();
            for plane in planes.iter() {
                if plane.config.is_some() {
                    used_planes.insert(plane.handle);
                } else {
                    used_planes.remove(&plane.handle);
                }
            }
        }

        result
    }

    #[instrument(level = "trace", parent = &self.span, skip(self, planes))]
    #[profiling::function]
    pub fn page_flip<'a>(
        &self,
        planes: impl IntoIterator<Item = PlaneState<'a>>,
        flip_flags: PageFlipFlags,
    ) -> Result<(), Error> {
        let flip_flags = self.flip_flags(flip_flags);

        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let current = self.state.read().unwrap();
        let mut used_planes = self.used_planes.lock().unwrap();
        let planes = planes.into_iter().collect::<Vec<_>>();

        // page flips work just like commits with fewer parameters..
        let prop_mapping = self.prop_mapping.read().unwrap();
        // Connector color properties are deliberately omitted (`None`): the kernel latches
        // them from the last commit, and re-emitting connector state on every flip makes the
        // kernel re-run its modeset checks and can cause sinks to renegotiate infoframes.
        let req = AtomicRequest::build_request(
            &prop_mapping,
            self.crtc,
            None,
            current.vrr,
            None,
            [],
            [],
            &*planes,
        )?;

        // .. and without `AtomicCommitFlags::AllowModeset`.
        // If we would set anything here, that would require a modeset, this would fail,
        // indicating a problem in our assumptions.
        trace!(?planes, "Queueing page flip: {:?}", req);
        let res = self
            .fd
            .atomic_commit(
                if flip_flags.contains(AtomicCommitFlags::PAGE_FLIP_EVENT) {
                    flip_flags | AtomicCommitFlags::NONBLOCK
                } else {
                    AtomicCommitFlags::NONBLOCK
                },
                req.build()?,
            )
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Page flip commit failed",
                    dev: self.fd.dev_path(),
                    source,
                })
            });

        if res.is_ok() {
            for plane in planes.iter() {
                if plane.config.is_some() {
                    used_planes.insert(plane.handle);
                } else {
                    used_planes.remove(&plane.handle);
                }
            }
        }

        res
    }

    // this helper function disconnects the plane.
    // this is mostly used to remove the contents quickly, e.g. on tty switch,
    // as other compositors might not make use of other planes,
    // leaving our e.g. cursor or overlays as a relict of a better time on the screen.
    pub fn clear_plane(&self, plane: plane::Handle) -> Result<(), Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let mut used_planes = self.used_planes.lock().unwrap();
        let mapping = self.prop_mapping.read().unwrap();
        let mut req = AtomicRequest::new(&mapping);
        req.reset_plane(plane)?;
        let req = req.build()?;

        let result = self
            .fd
            .atomic_commit(AtomicCommitFlags::empty(), req)
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Failed to commit on clear_plane",
                    dev: self.fd.dev_path(),
                    source,
                })
            });

        if result.is_ok() {
            used_planes.remove(&plane);
        }

        result
    }

    #[profiling::function]
    fn clear_state(&self) -> Result<(), Error> {
        if !self.active.load(Ordering::SeqCst) {
            return Err(Error::DeviceInactive);
        }

        let _guard = self.span.enter();
        let mut current = self.state.write().unwrap();
        let mut used_planes = self.used_planes.lock().unwrap();
        let mut prop_mapping = self.prop_mapping.write().unwrap();
        let mut req = AtomicRequest::new(&prop_mapping);
        // reset all planes we used
        for plane in used_planes.iter() {
            req.reset_plane(*plane)?;
        }

        // disable connectors again
        for conn in current.connectors.iter() {
            req.reset_connector(*conn)?;
        }

        // disable crtc
        req.reset_crtc(self.crtc)?;

        let res = self
            .fd
            .atomic_commit(AtomicCommitFlags::ALLOW_MODESET, req.build()?)
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Failed to commit on clear_state",
                    dev: self.fd.dev_path(),
                    source,
                })
            });

        if res.is_ok() {
            for conn in &current.connectors {
                prop_mapping.hdmi_link_originals.remove(conn);
            }
            used_planes.clear();
            current.clear();
        }

        res
    }

    pub(crate) fn reset_state<B: DevPath + ControlDevice + 'static>(
        &self,
        fd: Option<&B>,
    ) -> Result<(), Error> {
        let mut current = self.state.write().unwrap();
        let mut pending = self.pending.write().unwrap();
        let mut mapping = self.prop_mapping.write().unwrap();
        // A reprobe can change property IDs even if it fails partway through. A queued
        // frame can still reach commit() without staging its color state again.
        pending.resolved_color.needs_refresh = true;
        let mut snapshot = if let Some(fd) = fd {
            State::current_state(fd, self.crtc, &mut mapping)?
        } else {
            State::current_state(&*self.fd, self.crtc, &mut mapping)?
        };
        snapshot.retain_color_requests(&current);
        *current = snapshot;
        pending.resolved_color =
            pending.resolve_color_for(self.enum_values(), &mapping, &pending.connectors)?;
        drop(mapping);

        // Re-initialize the mode blob which might got lost after suspend/resume
        let blob = self.fd.create_property_blob(&pending.mode).map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Failed to create Property Blob for mode",
                dev: self.fd.dev_path(),
                source,
            })
        })?;

        let old_blob = std::mem::replace(&mut pending.blob, blob);
        let _ = self.fd.destroy_property_blob(old_blob.into());

        // Re-initialize the HDR metadata blob, which might have gotten lost after
        // suspend/resume; the pending color state then re-asserts itself on the next commit,
        // since the re-read current state reflects whatever survived.
        if let Some(meta) = pending.color_state.hdr_metadata {
            let hdr_blob = self
                .fd
                .create_property_blob(&color::ffi::HdrOutputMetadata::from(meta))
                .map_err(|source| {
                    Error::Access(AccessError {
                        errmsg: "Failed to create HDR metadata property blob",
                        dev: self.fd.dev_path(),
                        source,
                    })
                })?;
            let old_blob = std::mem::replace(&mut pending.resolved_color.hdr_blob, hdr_blob);
            if let property::Value::Blob(id) = old_blob {
                if id != 0 {
                    let _ = self.fd.destroy_property_blob(id);
                }
            }
        }

        // Recreate the vendor blob as well. Replacing the shared owner releases the old
        // blob only after all committed/pending references have gone away.
        pending.resolved_color.hdmi_vsif_blob = pending
            .color_state
            .hdmi_vsif
            .map(|meta| HdmiVsifBlob::new(self.fd.device_fd(), meta))
            .transpose()?;

        Ok(())
    }

    pub(crate) fn device_fd(&self) -> &DrmDeviceFd {
        self.fd.device_fd()
    }

    pub fn clear(&self) -> Result<(), Error> {
        self.clear_state()
    }
}

struct TestBuffer {
    fd: Arc<DrmDeviceInternal>,
    db: DumbBuffer,
    fb: framebuffer::Handle,
}

impl AsRef<framebuffer::Handle> for TestBuffer {
    fn as_ref(&self) -> &framebuffer::Handle {
        &self.fb
    }
}

impl Drop for TestBuffer {
    fn drop(&mut self) {
        let _ = self.fd.destroy_framebuffer(self.fb);
        let _ = self.fd.destroy_dumb_buffer(self.db);
    }
}

impl Drop for AtomicDrmSurface {
    fn drop(&mut self) {
        if !self.active.load(Ordering::SeqCst) {
            // the device is gone or we are on another tty
            // old state has been restored, we shouldn't touch it.
            // if we are on another tty the connectors will get disabled
            // by the device, when switching back
            return;
        }

        let _guard = self.span.enter();
        if let Err(err) = self.clear_state() {
            warn!("Unable to clear state: {}", err);
        }
    }
}

#[inline]
fn to_fixed<N: Coordinate>(n: N) -> u32 {
    f64::round(n.to_f64() * (1 << 16) as f64) as u32
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct DrmRotation: u8 {
        const ROTATE_0      =   0b00000001;
        const ROTATE_90     =   0b00000010;
        const ROTATE_180    =   0b00000100;
        const ROTATE_270    =   0b00001000;
        const REFLECT_X     =   0b00010000;
        const REFLECT_Y     =   0b00100000;
    }
}

impl From<Transform> for DrmRotation {
    #[inline]
    fn from(transform: Transform) -> Self {
        match transform {
            Transform::Normal => DrmRotation::ROTATE_0,
            Transform::_90 => DrmRotation::ROTATE_90,
            Transform::_180 => DrmRotation::ROTATE_180,
            Transform::_270 => DrmRotation::ROTATE_270,
            Transform::Flipped => DrmRotation::REFLECT_Y,
            Transform::Flipped90 => DrmRotation::REFLECT_Y | DrmRotation::ROTATE_90,
            Transform::Flipped180 => DrmRotation::REFLECT_Y | DrmRotation::ROTATE_180,
            Transform::Flipped270 => DrmRotation::REFLECT_Y | DrmRotation::ROTATE_270,
        }
    }
}

#[cfg(debug_assertions)]
struct AtomicRequest<'a> {
    mapping: &'a PropMapping,
    crtc_props: HashMap<crtc::Handle, HashMap<&'static str, property::Value<'a>>>,
    connector_props: HashMap<connector::Handle, HashMap<&'static str, property::Value<'a>>>,
    plane_props: HashMap<plane::Handle, HashMap<&'static str, property::Value<'a>>>,
    // Properties of colorop objects (plane color pipelines); raw since they are neither
    // name-unique nor per-plane.
    colorop_props: Vec<(drm::control::RawResourceHandle, property::Handle, u64)>,
}

#[cfg(not(debug_assertions))]
#[cfg_attr(not(debug_assertions), derive(Debug))]
struct AtomicRequest<'a> {
    mapping: &'a PropMapping,
    request: AtomicModeReq,
}

#[cfg(debug_assertions)]
impl fmt::Debug for AtomicRequest<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AtomicRequest")
            .field("crtcs", &self.crtc_props)
            .field("connectors", &self.connector_props)
            .field("plane", &self.plane_props)
            .field("colorops", &self.colorop_props)
            .finish()
    }
}

#[cfg(debug_assertions)]
impl<'a> AtomicRequest<'a> {
    fn new(mapping: &'a PropMapping) -> AtomicRequest<'a> {
        AtomicRequest {
            mapping,
            crtc_props: HashMap::new(),
            connector_props: HashMap::new(),
            plane_props: HashMap::new(),
            colorop_props: Vec::new(),
        }
    }

    fn set_connector(
        &mut self,
        conn: connector::Handle,
        crtc: crtc::Handle,
        color: Option<&ResolvedColorState>,
    ) -> Result<(), Error> {
        let connector_props = self.connector_props.entry(conn).or_default();
        connector_props.insert("CRTC_ID", property::Value::CRTC(Some(crtc)));
        if let Some(color) = color {
            if let Some(value) = color.colorspace_values.get(&conn) {
                connector_props.insert("Colorspace", property::Value::Unknown(*value));
            }
            if self.mapping.conn_prop_handle(conn, "HDR_OUTPUT_METADATA").is_ok() {
                connector_props.insert("HDR_OUTPUT_METADATA", color.hdr_blob);
            }
            if self
                .mapping
                .conn_prop_handle(conn, "NV_HDMI_VSIF_METADATA")
                .is_ok()
            {
                connector_props.insert("NV_HDMI_VSIF_METADATA", color.hdmi_vsif_value());
            }
            for (name, _, value) in self
                .mapping
                .hdmi_link_properties(conn, color.hdmi_links.get(&conn))?
            {
                connector_props.insert(name, value);
            }
            if let Some(max_bpc) = color.max_bpc {
                if self.mapping.conn_prop_handle(conn, "max bpc").is_ok() {
                    connector_props.insert("max bpc", property::Value::UnsignedRange(max_bpc));
                }
            }
        }
        Ok(())
    }

    fn reset_connector(&mut self, conn: connector::Handle) -> Result<(), Error> {
        let connector_props = self.connector_props.entry(conn).or_default();
        connector_props.insert("CRTC_ID", property::Value::CRTC(None));
        // Reset color signalling, so the next KMS client starts from a defined SDR state.
        // `max bpc` is left alone; there is no meaningful default to restore.
        if self.mapping.conn_prop_handle(conn, "Colorspace").is_ok() {
            // Default == DRM_MODE_COLORIMETRY_DEFAULT, a kernel uapi constant
            connector_props.insert("Colorspace", property::Value::Unknown(0));
        }
        if self.mapping.conn_prop_handle(conn, "HDR_OUTPUT_METADATA").is_ok() {
            connector_props.insert("HDR_OUTPUT_METADATA", property::Value::Blob(0));
        }
        if self
            .mapping
            .conn_prop_handle(conn, "NV_HDMI_VSIF_METADATA")
            .is_ok()
        {
            connector_props.insert("NV_HDMI_VSIF_METADATA", property::Value::Blob(0));
        }
        for (name, _, value) in self.mapping.hdmi_link_properties(conn, None)? {
            connector_props.insert(name, value);
        }
        Ok(())
    }

    fn set_crtc(
        &mut self,
        crtc: crtc::Handle,
        mode: Option<property::Value<'static>>,
        vrr: bool,
    ) -> Result<(), Error> {
        let crtc_props = self.crtc_props.entry(crtc).or_default();

        crtc_props.insert("ACTIVE", property::Value::Boolean(true));
        if let Some(blob) = mode {
            crtc_props.insert("MODE_ID", blob);
        }
        if self.mapping.crtc_prop_handle(crtc, "VRR_ENABLED").is_ok() {
            crtc_props.insert("VRR_ENABLED", property::Value::Boolean(vrr));
        } else if vrr {
            return Err(Error::UnknownProperty {
                handle: crtc.into(),
                name: "VRR_ENABLED",
            });
        }

        Ok(())
    }

    fn reset_crtc(&mut self, crtc: crtc::Handle) -> Result<(), Error> {
        let crtc_props = self.crtc_props.entry(crtc).or_default();

        crtc_props.insert("ACTIVE", property::Value::Boolean(false));
        crtc_props.insert("MODE_ID", property::Value::Blob(0));
        if self.mapping.crtc_prop_handle(crtc, "VRR_ENABLED").is_ok() {
            crtc_props.insert("VRR_ENABLED", property::Value::Boolean(false));
        }
        Ok(())
    }

    fn set_plane(&mut self, crtc: crtc::Handle, plane_state: &PlaneState<'a>) -> Result<(), Error> {
        let handle = plane_state.handle;
        let plane_props = self.plane_props.entry(handle).or_default();

        if let Some(config) = plane_state.config.as_ref() {
            plane_props.insert("CRTC_ID", property::Value::CRTC(Some(crtc)));
            plane_props.insert("FB_ID", property::Value::Framebuffer(Some(config.fb)));
            // these are 16.16. fixed point
            plane_props.insert(
                "SRC_X",
                property::Value::UnsignedRange(to_fixed(config.src.loc.x) as u64),
            );
            plane_props.insert(
                "SRC_Y",
                property::Value::UnsignedRange(to_fixed(config.src.loc.y) as u64),
            );
            plane_props.insert(
                "SRC_W",
                property::Value::UnsignedRange(to_fixed(config.src.size.w) as u64),
            );
            plane_props.insert(
                "SRC_H",
                property::Value::UnsignedRange(to_fixed(config.src.size.h) as u64),
            );

            plane_props.insert("CRTC_X", property::Value::SignedRange(config.dst.loc.x as i64));
            plane_props.insert("CRTC_Y", property::Value::SignedRange(config.dst.loc.y as i64));
            plane_props.insert("CRTC_W", property::Value::UnsignedRange(config.dst.size.w as u64));
            plane_props.insert("CRTC_H", property::Value::UnsignedRange(config.dst.size.h as u64));

            if self.mapping.plane_prop_handle(handle, "rotation").is_ok() {
                plane_props.insert(
                    "rotation",
                    property::Value::Bitmask(DrmRotation::from(config.transform).bits() as u64),
                );
            } else if config.transform != Transform::Normal {
                // if we are missing the rotation property we can no rely on
                // the driver to report a non working configuration and can
                // only guarantee that Transform::Normal (no rotation) will
                // work
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "rotation",
                });
            }
            if self.mapping.plane_prop_handle(handle, "alpha").is_ok() {
                plane_props.insert(
                    "alpha",
                    property::Value::UnsignedRange((config.alpha * u16::MAX as f32).round() as u64),
                );
            } else if config.alpha != 1.0 {
                // if we are missing the alpha property we can not display any transparent alpha values
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "alpha",
                });
            }
            if self.mapping.plane_prop_handle(handle, "FB_DAMAGE_CLIPS").is_ok() {
                if let Some(damage) = config.damage_clips.as_ref() {
                    plane_props.insert("FB_DAMAGE_CLIPS", *damage);
                } else {
                    plane_props.insert("FB_DAMAGE_CLIPS", property::Value::Blob(0));
                }
            }
            if self.mapping.plane_prop_handle(handle, "IN_FENCE_FD").is_ok() {
                if let Some(fence) = config.fence.as_ref().map(|f| f.as_raw_fd()) {
                    plane_props.insert("IN_FENCE_FD", property::Value::SignedRange(fence as i64));
                } else {
                    plane_props.insert("IN_FENCE_FD", property::Value::SignedRange(-1));
                }
            } else if config.fence.is_some() {
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "IN_FENCE_FD",
                });
            }
            if self.mapping.plane_prop_handle(handle, "COLOR_PIPELINE").is_ok() {
                if let Some(pipeline) = config.color_pipeline {
                    plane_props.insert("COLOR_PIPELINE", property::Value::Unknown(pipeline.pipeline_id()));
                    self.colorop_props.extend_from_slice(pipeline.props());
                } else {
                    plane_props.insert("COLOR_PIPELINE", property::Value::Unknown(0));
                }
            } else if config.color_pipeline.is_some() {
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "COLOR_PIPELINE",
                });
            }
        } else {
            self.reset_plane(handle)?;
        }

        Ok(())
    }

    fn reset_plane(&mut self, plane: plane::Handle) -> Result<(), Error> {
        let plane_props = self.plane_props.entry(plane).or_default();

        plane_props.insert("CRTC_ID", property::Value::CRTC(None));
        plane_props.insert("FB_ID", property::Value::Framebuffer(None));
        // these are 16.16. fixed point
        plane_props.insert("SRC_X", property::Value::UnsignedRange(0u64));
        plane_props.insert("SRC_Y", property::Value::UnsignedRange(0u64));
        plane_props.insert("SRC_W", property::Value::UnsignedRange(0u64));
        plane_props.insert("SRC_H", property::Value::UnsignedRange(0u64));

        plane_props.insert("CRTC_X", property::Value::SignedRange(0i64));
        plane_props.insert("CRTC_Y", property::Value::SignedRange(0i64));
        plane_props.insert("CRTC_W", property::Value::UnsignedRange(0u64));
        plane_props.insert("CRTC_H", property::Value::UnsignedRange(0u64));

        if self.mapping.plane_prop_handle(plane, "rotation").is_ok() {
            plane_props.insert(
                "rotation",
                property::Value::Bitmask(DrmRotation::from(Transform::Normal).bits() as u64),
            );
        }
        if self.mapping.plane_prop_handle(plane, "alpha").is_ok() {
            plane_props.insert("alpha", property::Value::UnsignedRange(0xffff));
        }
        if self.mapping.plane_prop_handle(plane, "FB_DAMAGE_CLIPS").is_ok() {
            plane_props.insert("FB_DAMAGE_CLIPS", property::Value::Blob(0));
        }
        if self.mapping.plane_prop_handle(plane, "IN_FENCE_FD").is_ok() {
            plane_props.insert("IN_FENCE_FD", property::Value::SignedRange(-1));
        }
        if self.mapping.plane_prop_handle(plane, "COLOR_PIPELINE").is_ok() {
            plane_props.insert("COLOR_PIPELINE", property::Value::Unknown(0));
        }
        Ok(())
    }

    fn build(&self) -> Result<AtomicModeReq, Error> {
        let mut req = AtomicModeReq::new();

        for (crtc, props) in &self.crtc_props {
            for (name, value) in props {
                req.add_property(*crtc, self.mapping.crtc_prop_handle(*crtc, name)?, *value);
            }
        }
        for (conn, props) in &self.connector_props {
            for (name, value) in props {
                req.add_property(*conn, self.mapping.conn_prop_handle(*conn, name)?, *value);
            }
        }
        for (plane, props) in &self.plane_props {
            for (name, value) in props {
                req.add_property(*plane, self.mapping.plane_prop_handle(*plane, name)?, *value);
            }
        }
        for &(colorop, prop, value) in &self.colorop_props {
            req.add_raw_property(colorop, prop, value);
        }

        Ok(req)
    }
}

#[cfg(not(debug_assertions))]
impl<'a> AtomicRequest<'a> {
    fn new(mapping: &'a PropMapping) -> AtomicRequest<'a> {
        AtomicRequest {
            mapping,
            request: AtomicModeReq::new(),
        }
    }

    fn set_connector(
        &mut self,
        conn: connector::Handle,
        crtc: crtc::Handle,
        color: Option<&ResolvedColorState>,
    ) -> Result<(), Error> {
        self.request.add_property(
            conn,
            self.mapping.conn_prop_handle(conn, "CRTC_ID")?,
            property::Value::CRTC(Some(crtc)),
        );
        if let Some(color) = color {
            if let Some(value) = color.colorspace_values.get(&conn) {
                self.request.add_property(
                    conn,
                    self.mapping.conn_prop_handle(conn, "Colorspace")?,
                    property::Value::Unknown(*value),
                );
            }
            if let Ok(prop) = self.mapping.conn_prop_handle(conn, "HDR_OUTPUT_METADATA") {
                self.request.add_property(conn, prop, color.hdr_blob);
            }
            if let Ok(prop) = self.mapping.conn_prop_handle(conn, "NV_HDMI_VSIF_METADATA") {
                self.request.add_property(conn, prop, color.hdmi_vsif_value());
            }
            for (_, prop, value) in self
                .mapping
                .hdmi_link_properties(conn, color.hdmi_links.get(&conn))?
            {
                self.request.add_property(conn, prop, value);
            }
            if let Some(max_bpc) = color.max_bpc {
                if let Ok(prop) = self.mapping.conn_prop_handle(conn, "max bpc") {
                    self.request
                        .add_property(conn, prop, property::Value::UnsignedRange(max_bpc));
                }
            }
        }
        Ok(())
    }

    fn reset_connector(&mut self, conn: connector::Handle) -> Result<(), Error> {
        self.request.add_property(
            conn,
            self.mapping.conn_prop_handle(conn, "CRTC_ID")?,
            property::Value::CRTC(None),
        );
        // Reset color signalling, so the next KMS client starts from a defined SDR state.
        // `max bpc` is left alone; there is no meaningful default to restore.
        if let Ok(prop) = self.mapping.conn_prop_handle(conn, "Colorspace") {
            // Default == DRM_MODE_COLORIMETRY_DEFAULT, a kernel uapi constant
            self.request.add_property(conn, prop, property::Value::Unknown(0));
        }
        if let Ok(prop) = self.mapping.conn_prop_handle(conn, "HDR_OUTPUT_METADATA") {
            self.request.add_property(conn, prop, property::Value::Blob(0));
        }
        if let Ok(prop) = self.mapping.conn_prop_handle(conn, "NV_HDMI_VSIF_METADATA") {
            self.request.add_property(conn, prop, property::Value::Blob(0));
        }
        for (_, prop, value) in self.mapping.hdmi_link_properties(conn, None)? {
            self.request.add_property(conn, prop, value);
        }
        Ok(())
    }

    fn set_crtc(
        &mut self,
        crtc: crtc::Handle,
        mode: Option<property::Value<'static>>,
        vrr: bool,
    ) -> Result<(), Error> {
        if let Some(blob) = mode {
            self.request
                .add_property(crtc, self.mapping.crtc_prop_handle(crtc, "MODE_ID")?, blob);
        }

        self.request.add_property(
            crtc,
            self.mapping.crtc_prop_handle(crtc, "ACTIVE")?,
            property::Value::Boolean(true),
        );

        if let Ok(vrr_prop) = self.mapping.crtc_prop_handle(crtc, "VRR_ENABLED") {
            self.request
                .add_property(crtc, vrr_prop, property::Value::Boolean(vrr));
        } else if vrr {
            return Err(Error::UnknownProperty {
                handle: crtc.into(),
                name: "VRR_ENABLED",
            });
        }

        Ok(())
    }

    fn reset_crtc(&mut self, crtc: crtc::Handle) -> Result<(), Error> {
        self.request.add_property(
            crtc,
            self.mapping.crtc_prop_handle(crtc, "ACTIVE")?,
            property::Value::Boolean(false),
        );
        self.request.add_property(
            crtc,
            self.mapping.crtc_prop_handle(crtc, "MODE_ID")?,
            property::Value::Blob(0),
        );
        if let Ok(prop) = self.mapping.crtc_prop_handle(crtc, "VRR_ENABLED") {
            self.request
                .add_property(crtc, prop, property::Value::Boolean(false));
        }
        Ok(())
    }

    fn set_plane(&mut self, crtc: crtc::Handle, plane_state: &PlaneState<'_>) -> Result<(), Error> {
        let handle = plane_state.handle;
        if let Some(config) = plane_state.config.as_ref() {
            // connect the plane to the CRTC
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "CRTC_ID")?,
                property::Value::CRTC(Some(crtc)),
            );

            // Set the fb for the plane
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "FB_ID")?,
                property::Value::Framebuffer(Some(config.fb)),
            );

            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "SRC_X")?,
                // these are 16.16. fixed point
                property::Value::UnsignedRange(to_fixed(config.src.loc.x) as u64),
            );
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "SRC_Y")?,
                // these are 16.16. fixed point
                property::Value::UnsignedRange(to_fixed(config.src.loc.y) as u64),
            );
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "SRC_W")?,
                // these are 16.16. fixed point
                property::Value::UnsignedRange(to_fixed(config.src.size.w) as u64),
            );
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "SRC_H")?,
                // these are 16.16. fixed point
                property::Value::UnsignedRange(to_fixed(config.src.size.h) as u64),
            );

            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "CRTC_X")?,
                property::Value::SignedRange(config.dst.loc.x as i64),
            );
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "CRTC_Y")?,
                property::Value::SignedRange(config.dst.loc.y as i64),
            );
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "CRTC_W")?,
                property::Value::UnsignedRange(config.dst.size.w as u64),
            );
            self.request.add_property(
                handle,
                self.mapping.plane_prop_handle(handle, "CRTC_H")?,
                property::Value::UnsignedRange(config.dst.size.h as u64),
            );
            if let Ok(prop) = self.mapping.plane_prop_handle(handle, "rotation") {
                self.request.add_property(
                    handle,
                    prop,
                    property::Value::Bitmask(DrmRotation::from(config.transform).bits() as u64),
                );
            } else if config.transform != Transform::Normal {
                // if we are missing the rotation property we can no rely on
                // the driver to report a non working configuration and can
                // only guarantee that Transform::Normal (no rotation) will
                // work
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "rotation",
                });
            }
            if let Ok(prop) = self.mapping.plane_prop_handle(handle, "alpha") {
                self.request.add_property(
                    handle,
                    prop,
                    property::Value::UnsignedRange((config.alpha * u16::MAX as f32).round() as u64),
                );
            } else if config.alpha != 1.0 {
                // if we are missing the alpha property we can not display any transparent alpha values
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "alpha",
                });
            }
            if let Ok(prop) = self.mapping.plane_prop_handle(handle, "FB_DAMAGE_CLIPS") {
                if let Some(damage) = config.damage_clips.as_ref() {
                    self.request.add_property(handle, prop, *damage);
                } else {
                    self.request.add_property(handle, prop, property::Value::Blob(0));
                }
            }
            if let Ok(prop) = self.mapping.plane_prop_handle(handle, "IN_FENCE_FD") {
                if let Some(fence) = config.fence.as_ref().map(|f| f.as_raw_fd()) {
                    self.request
                        .add_property(handle, prop, property::Value::SignedRange(fence as i64));
                } else {
                    self.request
                        .add_property(handle, prop, property::Value::SignedRange(-1));
                }
            } else if config.fence.is_some() {
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "IN_FENCE_FD",
                });
            }
            if let Ok(prop) = self.mapping.plane_prop_handle(handle, "COLOR_PIPELINE") {
                if let Some(pipeline) = config.color_pipeline {
                    self.request
                        .add_property(handle, prop, property::Value::Unknown(pipeline.pipeline_id()));
                    for &(colorop, colorop_prop, value) in pipeline.props() {
                        self.request.add_raw_property(colorop, colorop_prop, value);
                    }
                } else {
                    self.request
                        .add_property(handle, prop, property::Value::Unknown(0));
                }
            } else if config.color_pipeline.is_some() {
                return Err(Error::UnknownProperty {
                    handle: handle.into(),
                    name: "COLOR_PIPELINE",
                });
            }
        } else {
            self.reset_plane(handle)?;
        }

        Ok(())
    }

    fn reset_plane(&mut self, plane: plane::Handle) -> Result<(), Error> {
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "CRTC_ID")?,
            property::Value::CRTC(None),
        );

        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "FB_ID")?,
            property::Value::Framebuffer(None),
        );

        // reset the plane properties
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "SRC_X")?,
            // these are 16.16. fixed point
            property::Value::UnsignedRange(0u64),
        );
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "SRC_Y")?,
            // these are 16.16. fixed point
            property::Value::UnsignedRange(0u64),
        );
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "SRC_W")?,
            // these are 16.16. fixed point
            property::Value::UnsignedRange(0u64),
        );
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "SRC_H")?,
            // these are 16.16. fixed point
            property::Value::UnsignedRange(0u64),
        );

        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "CRTC_X")?,
            property::Value::SignedRange(0i64),
        );
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "CRTC_Y")?,
            property::Value::SignedRange(0i64),
        );
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "CRTC_W")?,
            property::Value::UnsignedRange(0u64),
        );
        self.request.add_property(
            plane,
            self.mapping.plane_prop_handle(plane, "CRTC_H")?,
            property::Value::UnsignedRange(0u64),
        );
        if let Ok(prop) = self.mapping.plane_prop_handle(plane, "rotation") {
            self.request.add_property(
                plane,
                prop,
                property::Value::Bitmask(DrmRotation::from(Transform::Normal).bits() as u64),
            );
        }
        if let Ok(prop) = self.mapping.plane_prop_handle(plane, "alpha") {
            self.request
                .add_property(plane, prop, property::Value::UnsignedRange(0xffff));
        }
        if let Ok(prop) = self.mapping.plane_prop_handle(plane, "FB_DAMAGE_CLIPS") {
            self.request.add_property(plane, prop, property::Value::Blob(0));
        }
        if let Ok(prop) = self.mapping.plane_prop_handle(plane, "IN_FENCE_FD") {
            self.request
                .add_property(plane, prop, property::Value::SignedRange(-1));
        }
        if let Ok(prop) = self.mapping.plane_prop_handle(plane, "COLOR_PIPELINE") {
            self.request
                .add_property(plane, prop, property::Value::Unknown(0));
        }
        Ok(())
    }

    fn build(&self) -> Result<AtomicModeReq, Error> {
        Ok(self.request.clone())
    }
}

impl<'a> AtomicRequest<'a> {
    // Keep the candidate connector state and supplied framebuffer in the same atomic
    // request; testing connector properties alone cannot validate the display pipeline.
    #[allow(clippy::too_many_arguments)]
    fn build_request(
        mapping: &'a PropMapping,
        crtc: crtc::Handle,
        blob: Option<property::Value<'static>>,
        vrr: bool,
        color: Option<&ResolvedColorState>,
        connectors: impl IntoIterator<Item = &'a connector::Handle>,
        removed_connectors: impl IntoIterator<Item = &'a connector::Handle>,
        planes: impl IntoIterator<Item = &'a PlaneState<'a>>,
    ) -> Result<AtomicRequest<'a>, Error> {
        let mut req = AtomicRequest::new(mapping);

        // requests consist out of a set of properties and their new values
        // for different drm objects (crtc, plane, connector, ...).

        // for every connector that is new, we need to set our crtc_id
        // (and the color state, if this is a full commit rather than a page flip)
        for conn in connectors {
            req.set_connector(*conn, crtc, color)?;
        }

        // for every connector that got removed, we need to set no crtc_id.
        // (this is a bit problematic, because this means we need to remove, commit, add, commit
        // in the right order to move a connector to another surface. otherwise we disable the
        // the connector here again...)
        for conn in removed_connectors {
            req.reset_connector(*conn)?;
        }

        // Set the crtc properties (active, mode_id, vrr_enabled).
        req.set_crtc(crtc, blob, vrr)?;

        for plane_state in planes.into_iter() {
            req.set_plane(crtc, plane_state)?;
        }

        Ok(req)
    }
}

fn color_state_test_request<'a>(
    mapping: &'a PropMapping,
    crtc: crtc::Handle,
    primary: plane::Handle,
    current: &'a State,
    pending: &'a State,
    color: &'a ResolvedColorState,
    planes: &'a [PlaneState<'a>],
) -> Result<AtomicRequest<'a>, Error> {
    if !planes
        .iter()
        .any(|plane| plane.handle == primary && plane.config.is_some())
    {
        return Err(Error::NoFramebuffer(primary));
    }
    AtomicRequest::build_request(
        mapping,
        crtc,
        Some(pending.blob),
        pending.vrr,
        Some(color),
        &pending.connectors,
        current.connectors.difference(&pending.connectors),
        planes,
    )
}

#[cfg(test)]
mod test {
    use crate::{
        backend::drm::surface::atomic::to_fixed,
        utils::{Physical, Rectangle},
    };

    use super::{AtomicDrmSurface, read_crtc_flags};

    #[test]
    fn commit_test_preserves_einval_for_color_recovery() {
        use super::*;
        use std::{io, num::NonZeroU32};

        let crtc = crtc::Handle::from(NonZeroU32::new(1).unwrap());
        let failure =
            |changed, errno| commit_test_error(crtc, None, changed, io::Error::from_raw_os_error(errno));
        for errno in [libc::EINVAL, libc::EBUSY, libc::EACCES] {
            assert!(
                matches!(failure(true, errno), Error::Access(err) if err.source.raw_os_error() == Some(errno))
            );
        }
        assert!(matches!(failure(false, libc::EINVAL), Error::TestFailed(_)));
        assert!(matches!(failure(true, libc::EIO), Error::TestFailed(_)));
    }

    #[test]
    fn hdmi_link_resolves_per_connector_and_rejects_incomplete_pairs() {
        use super::*;
        use std::num::NonZeroU32;

        let a = connector::Handle::from(NonZeroU32::new(1).unwrap());
        let b = connector::Handle::from(NonZeroU32::new(2).unwrap());
        let prop = |id| property::Handle::from(NonZeroU32::new(id).unwrap());
        let mut mapping = PropMapping::default();
        for (conn, format, depth) in [(a, 11, 12), (b, 13, 14)] {
            mapping.connectors.insert(
                conn,
                HashMap::from([
                    ("CRTC_ID".into(), prop(9)),
                    (HDMI_FORMAT.into(), prop(format)),
                    (HDMI_BPC.into(), prop(depth)),
                ]),
            );
        }
        let enums = HashMap::from([
            ((prop(11), "RGB"), 45),
            ((prop(12), "10"), 87),
            ((prop(12), "12"), 23),
            ((prop(13), "RGB"), 72),
            ((prop(14), "10"), 33),
            ((prop(14), "Auto"), 12),
        ]);
        let resolve = |mapping: &PropMapping, connectors: &[connector::Handle], bpc| {
            let color = ConnectorColorState {
                hdmi_link: Some(HdmiLink {
                    format: HdmiColorFormat::Rgb,
                    bpc,
                }),
                ..Default::default()
            };
            resolve_color_state(
                |prop, name| Ok(enums.get(&(prop, name)).copied()),
                mapping,
                &color,
                property::Value::Blob(0),
                None,
                connectors.iter().copied(),
            )
        };
        let ten = resolve(&mapping, &[a, b], 10).unwrap();
        assert_eq!(ten.hdmi_links[&a], HdmiLinkValues { format: 45, bpc: 87 });
        assert_eq!(ten.hdmi_links[&b], HdmiLinkValues { format: 72, bpc: 33 });
        let color = resolve(&mapping, &[a], 12).unwrap();
        assert_eq!(color.hdmi_links[&a], HdmiLinkValues { format: 45, bpc: 23 });
        assert!(matches!(
            resolve(&mapping, &[a, b], 12),
            Err(Error::UnknownProperty { name: HDMI_BPC, handle }) if handle == b.into()
        ));
        let mut no_rgb = mapping.clone();
        no_rgb
            .connectors
            .get_mut(&a)
            .unwrap()
            .insert(HDMI_FORMAT.into(), prop(15));
        assert!(matches!(
            resolve(&no_rgb, &[a], 12),
            Err(Error::UnknownProperty {
                name: HDMI_FORMAT,
                ..
            })
        ));
        assert!(matches!(
            read_hdmi_link(&mapping, a, &[prop(11)], &[45]),
            Err(Error::UnknownProperty { name: HDMI_BPC, .. })
        ));

        let crtc = crtc::Handle::from(NonZeroU32::new(3).unwrap());
        for missing in [HDMI_FORMAT, HDMI_BPC] {
            let mut partial = mapping.clone();
            partial.connectors.get_mut(&a).unwrap().remove(missing);
            assert!(
                matches!(resolve(&partial, &[a], 12), Err(Error::UnknownProperty { name, .. }) if name == missing)
            );
            let mut req = AtomicRequest::new(&partial);
            req.set_connector(a, crtc, Some(&ResolvedColorState::default()))
                .unwrap();
            assert!(req.set_connector(a, crtc, Some(&color)).is_err());
            partial.hdmi_link_originals.insert(a, color.hdmi_links[&a]);
            assert!(AtomicRequest::new(&partial).reset_connector(a).is_err());
        }
    }

    #[test]
    fn reset_preserves_only_confirmed_color_requests_for_rollback() {
        use super::*;
        use std::num::NonZeroU32;

        let conn = connector::Handle::from(NonZeroU32::new(1).unwrap());
        let mut accepted = State {
            active: true,
            mode: Mode::from(drm_ffi::drm_mode_modeinfo::default()),
            blob: property::Value::Blob(400),
            vrr: false,
            connectors: HashSet::from([conn]),
            color_state: ConnectorColorState {
                hdmi_vsif: Some(HdmiVsifMetadata::low_latency_dolby_vision()),
                hdmi_link: Some(HdmiLink {
                    format: HdmiColorFormat::Rgb,
                    bpc: 12,
                }),
                max_bpc: Some(12),
                ..Default::default()
            },
            resolved_color: ResolvedColorState {
                hdmi_links: HashMap::from([(conn, HdmiLinkValues { format: 7, bpc: 9 })]),
                max_bpc: Some(12),
                ..Default::default()
            },
        };
        let mut snapshot = accepted.clone();
        snapshot.color_state.hdmi_link = None;
        snapshot.color_state.max_bpc = None;
        let mut same = snapshot.clone();
        same.retain_color_requests(&accepted);
        assert_eq!(same, accepted);

        let mut changed = snapshot.clone();
        changed.resolved_color.max_bpc = Some(10);
        changed.resolved_color.hdmi_links.get_mut(&conn).unwrap().bpc = 8;
        changed.retain_color_requests(&accepted);
        assert_eq!(changed.color_state.hdmi_link, None);
        assert_eq!(changed.color_state.max_bpc, None);
        accepted.color_state.max_bpc = None;
        snapshot.retain_color_requests(&accepted);
        assert_eq!(snapshot.color_state.max_bpc, None);
    }

    #[test]
    fn hdmi_link_restore_survives_restage_failed_commit_and_detach() {
        use super::*;
        use std::num::NonZeroU32;

        let conn = connector::Handle::from(NonZeroU32::new(1).unwrap());
        let crtc = crtc::Handle::from(NonZeroU32::new(2).unwrap());
        let prop = |id| property::Handle::from(NonZeroU32::new(id).unwrap());
        let mut mapping = PropMapping::default();
        mapping.connectors.insert(
            conn,
            HashMap::from([
                ("CRTC_ID".into(), prop(3)),
                (HDMI_FORMAT.into(), prop(4)),
                (HDMI_BPC.into(), prop(5)),
            ]),
        );
        let original = read_hdmi_link(&mapping, conn, &[prop(5), prop(3), prop(4)], &[31, 2, 57]).unwrap();
        assert_eq!(original, HdmiLinkValues { format: 57, bpc: 31 });
        let sdr = State {
            active: true,
            mode: Mode::from(drm_ffi::drm_mode_modeinfo::default()),
            blob: property::Value::Blob(400),
            vrr: false,
            connectors: HashSet::from([conn]),
            color_state: ConnectorColorState::default(),
            resolved_color: ResolvedColorState::default(),
        };
        let mut explicit = sdr.clone();
        explicit.color_state.hdmi_link = Some(HdmiLink {
            format: HdmiColorFormat::Rgb,
            bpc: 12,
        });
        explicit
            .resolved_color
            .hdmi_links
            .insert(conn, HdmiLinkValues { format: 17, bpc: 13 });
        assert_ne!(sdr, explicit);
        let originals =
            hdmi_link_originals_after_commit(&mapping, &sdr, &explicit, |_| Ok(original)).unwrap();
        assert!(mapping.hdmi_link_originals.is_empty());
        assert_eq!(mapping.hdmi_link_properties(conn, None).unwrap().count(), 0);
        mapping.hdmi_link_originals = originals;

        // After a failed reprobe, even a queued frame must revalidate the depth.
        let mut queued = explicit.clone();
        queued.resolved_color.needs_refresh = true;
        assert_ne!(queued, explicit);
        assert!(matches!(
            queued.color_for_request(&mapping, |_, name| Ok((name == "RGB").then_some(17))),
            Err(Error::UnknownProperty { name: HDMI_BPC, .. })
        ));
        let refreshed = queued
            .color_for_request(&mapping, |id, name| {
                Ok(match name {
                    "RGB" if id == prop(4) => Some(17),
                    "12" if id == prop(5) => Some(67),
                    _ => None,
                })
            })
            .unwrap();
        assert_eq!(refreshed.hdmi_links[&conn].bpc, 67);
        assert_eq!(explicit.resolved_color.hdmi_links[&conn].bpc, 13);
        assert_eq!(mapping.hdmi_link_originals[&conn], original);

        let mut ten = explicit.clone();
        ten.color_state.hdmi_link.as_mut().unwrap().bpc = 10;
        ten.resolved_color.hdmi_links.get_mut(&conn).unwrap().bpc = 99;
        let no_read = |_| panic!("must not snapshot a forced link");
        mapping.hdmi_link_originals =
            hdmi_link_originals_after_commit(&mapping, &explicit, &ten, no_read).unwrap();
        assert_eq!(mapping.hdmi_link_originals[&conn], original);
        // An unsuccessful real commit leaves the old snapshot in force for a retry.
        let restored = hdmi_link_originals_after_commit(&mapping, &ten, &sdr, no_read).unwrap();
        assert!(restored.is_empty());
        assert_eq!(mapping.hdmi_link_originals[&conn], original);
        let mut snapshot = ten.clone();
        snapshot.color_state.hdmi_link = None;
        assert_ne!(snapshot, sdr);

        let mut exit = AtomicRequest::new(&mapping);
        exit.set_connector(conn, crtc, Some(&sdr.resolved_color)).unwrap();
        let mut detach = AtomicRequest::new(&mapping);
        detach.reset_connector(conn).unwrap();
        let mut flip = AtomicRequest::new(&mapping);
        flip.set_connector(conn, crtc, None).unwrap();
        #[cfg(debug_assertions)]
        for (name, raw) in [(HDMI_FORMAT, 57), (HDMI_BPC, 31)] {
            assert_eq!(exit.connector_props[&conn][name], property::Value::Unknown(raw));
            assert_eq!(detach.connector_props[&conn][name], property::Value::Unknown(raw));
            assert!(!flip.connector_props[&conn].contains_key(name));
        }
        assert!(exit.build().is_ok() && detach.build().is_ok() && flip.build().is_ok());
        let mut detached = ten.clone();
        detached.clear();
        assert!(
            hdmi_link_originals_after_commit(&mapping, &ten, &detached, no_read)
                .unwrap()
                .is_empty()
        );
        mapping.hdmi_link_originals = restored;
        assert_eq!(mapping.hdmi_link_properties(conn, None).unwrap().count(), 0);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn color_test_uses_supplied_framebuffer_plane_resets_and_gamma_reset() {
        use std::num::NonZeroU32;

        use crate::backend::drm::colorop::ResolvedColorPipeline;

        use super::*;

        let conn = connector::Handle::from(NonZeroU32::new(10).unwrap());
        let detached = connector::Handle::from(NonZeroU32::new(11).unwrap());
        let crtc = crtc::Handle::from(NonZeroU32::new(20).unwrap());
        let primary = plane::Handle::from(NonZeroU32::new(30).unwrap());
        let overlay = plane::Handle::from(NonZeroU32::new(31).unwrap());
        let framebuffer = framebuffer::Handle::from(NonZeroU32::new(100).unwrap());
        let gamma_prop = property::Handle::from(NonZeroU32::new(101).unwrap());
        let mut mapping = PropMapping::default();
        let properties = |names: &[&str]| {
            names
                .iter()
                .enumerate()
                .map(|(index, name)| {
                    (
                        (*name).to_owned(),
                        property::Handle::from(NonZeroU32::new(index as u32 + 200).unwrap()),
                    )
                })
                .collect::<HashMap<_, _>>()
        };
        mapping.connectors.insert(
            conn,
            properties(&[
                "CRTC_ID",
                "Colorspace",
                "HDR_OUTPUT_METADATA",
                "NV_HDMI_VSIF_METADATA",
                HDMI_FORMAT,
                HDMI_BPC,
            ]),
        );
        mapping
            .connectors
            .insert(detached, mapping.connectors[&conn].clone());
        mapping.crtcs.insert(crtc, properties(&["MODE_ID", "ACTIVE"]));
        for plane in [primary, overlay] {
            mapping.planes.insert(
                plane,
                properties(&[
                    "CRTC_ID",
                    "FB_ID",
                    "SRC_X",
                    "SRC_Y",
                    "SRC_W",
                    "SRC_H",
                    "CRTC_X",
                    "CRTC_Y",
                    "CRTC_W",
                    "CRTC_H",
                    "COLOR_PIPELINE",
                ]),
            );
        }
        let pending = State {
            active: true,
            mode: Mode::from(drm_ffi::drm_mode_modeinfo::default()),
            blob: property::Value::Blob(400),
            vrr: false,
            connectors: HashSet::from([conn]),
            color_state: ConnectorColorState::default(),
            resolved_color: ResolvedColorState::default(),
        };
        mapping
            .hdmi_link_originals
            .insert(detached, HdmiLinkValues { format: 71, bpc: 61 });
        let candidate = ResolvedColorState {
            colorspace_values: HashMap::from([(conn, 9)]),
            hdmi_links: HashMap::from([(conn, HdmiLinkValues { format: 21, bpc: 39 })]),
            hdr_blob: property::Value::Blob(401),
            ..Default::default()
        };
        let mut current = pending.clone();
        current.connectors.insert(detached);
        let gamma_reset = ResolvedColorPipeline::with_gamma_lut(None, crtc.into(), gamma_prop, None);
        let planes = [
            PlaneState {
                handle: primary,
                config: Some(PlaneConfig {
                    src: Rectangle::from_size((3840, 2160).into()).to_f64(),
                    dst: Rectangle::from_size((3840, 2160).into()),
                    transform: Transform::Normal,
                    alpha: 1.0,
                    damage_clips: None,
                    fb: framebuffer,
                    fence: None,
                    color_pipeline: Some(&gamma_reset),
                }),
            },
            PlaneState {
                handle: overlay,
                config: None,
            },
        ];
        let req = color_state_test_request(&mapping, crtc, primary, &current, &pending, &candidate, &planes)
            .unwrap();
        assert_eq!(
            req.plane_props[&primary]["FB_ID"],
            property::Value::Framebuffer(Some(framebuffer))
        );
        assert_eq!(
            req.plane_props[&overlay]["FB_ID"],
            property::Value::Framebuffer(None)
        );
        assert_eq!(req.plane_props[&overlay]["CRTC_ID"], property::Value::CRTC(None));
        assert_eq!(
            req.connector_props[&conn]["HDR_OUTPUT_METADATA"],
            candidate.hdr_blob
        );
        assert_eq!(
            req.connector_props[&conn]["NV_HDMI_VSIF_METADATA"],
            property::Value::Blob(0)
        );
        assert_eq!(
            req.connector_props[&conn][HDMI_FORMAT],
            property::Value::Unknown(21)
        );
        assert_eq!(req.connector_props[&conn][HDMI_BPC], property::Value::Unknown(39));
        assert_eq!(
            req.connector_props[&detached][HDMI_FORMAT],
            property::Value::Unknown(71)
        );
        assert_eq!(
            req.connector_props[&detached][HDMI_BPC],
            property::Value::Unknown(61)
        );
        assert_eq!(req.crtc_props[&crtc]["MODE_ID"], pending.blob);
        assert_eq!(
            req.connector_props[&detached]["CRTC_ID"],
            property::Value::CRTC(None)
        );
        assert_eq!(
            req.connector_props[&detached]["NV_HDMI_VSIF_METADATA"],
            property::Value::Blob(0)
        );
        assert!(req.colorop_props.contains(&(crtc.into(), gamma_prop, 0)));
        assert!(req.build().is_ok());
        assert_eq!(pending.color_state, ConnectorColorState::default());

        // A caller cannot silently turn this into a connector-only test, or supply only
        // an overlay framebuffer while leaving the primary plane out of the request.
        for missing_primary in [&planes[0..0], &planes[1..]] {
            assert!(matches!(
                color_state_test_request(&mapping, crtc, primary, &current, &pending, &candidate, missing_primary),
                Err(Error::NoFramebuffer(handle)) if handle == primary
            ));
        }
    }

    #[test]
    fn vsif_requires_property_on_every_connector() {
        use std::num::NonZeroU32;

        use super::*;

        fn no_enum(_: property::Handle, _: &str) -> Result<Option<u64>, Error> {
            panic!("no enum property should be queried")
        }
        let conn = connector::Handle::from(NonZeroU32::new(10).unwrap());
        let other = connector::Handle::from(NonZeroU32::new(11).unwrap());
        let prop = property::Handle::from(NonZeroU32::new(20).unwrap());
        let mut mapping = PropMapping::default();
        mapping
            .connectors
            .insert(conn, HashMap::from([("NV_HDMI_VSIF_METADATA".into(), prop)]));
        mapping.connectors.insert(other, HashMap::new());
        let color = ConnectorColorState {
            hdmi_vsif: Some(HdmiVsifMetadata::low_latency_dolby_vision()),
            ..Default::default()
        };
        assert!(
            resolve_color_state(no_enum, &mapping, &color, property::Value::Blob(0), None, [conn]).is_ok()
        );
        assert!(matches!(
            resolve_color_state(
                no_enum,
                &mapping,
                &color,
                property::Value::Blob(0),
                None,
                [conn, other]
            ),
            Err(Error::UnknownProperty {
                name: "NV_HDMI_VSIF_METADATA",
                ..
            })
        ));
        assert!(
            resolve_color_state(
                no_enum,
                &mapping,
                &ConnectorColorState::default(),
                property::Value::Blob(0),
                None,
                [conn, other]
            )
            .is_ok()
        );
    }

    #[test]
    #[cfg(debug_assertions)]
    fn vsif_is_cleared_on_sdr_and_detach_but_omitted_on_page_flip() {
        use std::num::NonZeroU32;

        use super::*;

        let conn = connector::Handle::from(NonZeroU32::new(10).unwrap());
        let crtc = crtc::Handle::from(NonZeroU32::new(11).unwrap());
        let prop = property::Handle::from(NonZeroU32::new(20).unwrap());
        let mut mapping = PropMapping::default();
        mapping
            .connectors
            .insert(conn, HashMap::from([("NV_HDMI_VSIF_METADATA".into(), prop)]));

        let mut sdr_request = AtomicRequest::new(&mapping);
        sdr_request
            .set_connector(conn, crtc, Some(&ResolvedColorState::default()))
            .unwrap();
        assert_eq!(
            sdr_request.connector_props[&conn]["NV_HDMI_VSIF_METADATA"],
            property::Value::Blob(0)
        );

        let mut flip_request = AtomicRequest::new(&mapping);
        flip_request.set_connector(conn, crtc, None).unwrap();
        assert!(!flip_request.connector_props[&conn].contains_key("NV_HDMI_VSIF_METADATA"));

        let mut detach_request = AtomicRequest::new(&mapping);
        detach_request.reset_connector(conn).unwrap();
        assert_eq!(
            detach_request.connector_props[&conn]["NV_HDMI_VSIF_METADATA"],
            property::Value::Blob(0)
        );
    }

    #[test]
    fn crtc_snapshot_reads_active_and_vrr_in_either_property_order() {
        use std::num::NonZeroU32;

        use drm::control::property;

        let active = property::Handle::from(NonZeroU32::new(23).unwrap());
        let mode = property::Handle::from(NonZeroU32::new(24).unwrap());
        let vrr = property::Handle::from(NonZeroU32::new(25).unwrap());
        for active_value in [0, 1] {
            for vrr_value in [0, 1] {
                // Real drivers can enumerate MODE_ID between the two flags.
                let properties = [(active, active_value), (mode, 853), (vrr, vrr_value)];
                let expected = (Some(active_value != 0), Some(vrr_value != 0));
                assert_eq!(read_crtc_flags(properties, Some(active), Some(vrr)), expected);
                assert_eq!(
                    read_crtc_flags(properties.into_iter().rev(), Some(active), Some(vrr)),
                    expected
                );
            }
        }
    }

    #[test]
    fn crtc_snapshot_leaves_missing_flags_unknown() {
        use std::num::NonZeroU32;

        use drm::control::property;

        let active = property::Handle::from(NonZeroU32::new(23).unwrap());
        let vrr = property::Handle::from(NonZeroU32::new(25).unwrap());
        assert_eq!(
            read_crtc_flags([(active, 1)], Some(active), Some(vrr)),
            (Some(true), None)
        );
        assert_eq!(
            read_crtc_flags([(vrr, 1)], Some(active), Some(vrr)),
            (None, Some(true))
        );
        assert_eq!(read_crtc_flags([(active, 1), (vrr, 1)], None, None), (None, None));
        assert_eq!(read_crtc_flags([], Some(active), Some(vrr)), (None, None));
    }

    fn is_send<S: Send>() {}

    #[test]
    fn surface_is_send() {
        is_send::<AtomicDrmSurface>();
    }

    #[test]
    fn test_fixed_point() {
        let geometry: Rectangle<f64, Physical> = Rectangle::from_size((1920.0, 1080.0).into());
        let fixed = to_fixed(geometry.size.w) as u64;
        assert_eq!(125829120, fixed);
    }

    #[test]
    fn test_fractional_fixed_point() {
        let geometry: Rectangle<f64, Physical> = Rectangle::from_size((1920.1, 1080.0).into());
        let fixed = to_fixed(geometry.size.w) as u64;
        assert_eq!(125835674, fixed);
    }
}
