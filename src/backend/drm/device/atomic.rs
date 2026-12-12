use std::collections::HashMap;
use std::os::unix::io::AsFd;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicBool, Ordering},
};

use drm::control::atomic::AtomicModeReq;
use drm::control::{
    AtomicCommitFlags, Device as ControlDevice, PropertyValueSet, ResourceHandle, connector, crtc,
    framebuffer, plane, property,
};

use super::DrmDeviceFd;
use crate::backend::drm::error::AccessError;
use crate::{backend::drm::error::Error, utils::DevPath};

use tracing::{debug, error, info_span, trace};

type OldState = (
    Vec<(connector::Handle, PropertyValueSet)>,
    Vec<(crtc::Handle, PropertyValueSet)>,
    Vec<(framebuffer::Handle, PropertyValueSet)>,
    Vec<(plane::Handle, PropertyValueSet)>,
);

pub(crate) const HDMI_FORMAT: &str = "NV_CONNECTOR_COLOR_FORMAT";
pub(crate) const HDMI_BPC: &str = "NV_CONNECTOR_OUTPUT_BPC";

/// Both values are connector-specific enum IDs, including the ID for a numeric depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HdmiLinkValues {
    pub format: u64,
    pub bpc: u64,
}

#[derive(Clone, Debug, Default)]
pub struct PropMapping {
    pub connectors: HashMap<connector::Handle, HashMap<String, property::Handle>>,
    pub crtcs: HashMap<crtc::Handle, HashMap<String, property::Handle>>,
    pub planes: HashMap<plane::Handle, HashMap<String, property::Handle>>,
    // Only committed overrides own a link. Keep the original pair across property
    // rescans and inactive surface drops until a real commit restores it.
    pub hdmi_link_originals: HashMap<connector::Handle, HdmiLinkValues>,
}

impl PropMapping {
    pub(crate) fn conn_prop_handle(
        &self,
        handle: connector::Handle,
        name: &'static str,
    ) -> Result<property::Handle, Error> {
        self.connectors
            .get(&handle)
            .ok_or(Error::UnknownConnector(handle))?
            .get(name)
            .ok_or_else(|| Error::UnknownProperty {
                handle: handle.into(),
                name,
            })
            .copied()
    }

    pub(crate) fn hdmi_link_handles(
        &self,
        conn: connector::Handle,
    ) -> Result<(property::Handle, property::Handle), Error> {
        Ok((
            self.conn_prop_handle(conn, HDMI_FORMAT)?,
            self.conn_prop_handle(conn, HDMI_BPC)?,
        ))
    }

    pub(crate) fn hdmi_link_properties(
        &self,
        conn: connector::Handle,
        requested: Option<&HdmiLinkValues>,
    ) -> Result<impl Iterator<Item = (&'static str, property::Handle, property::Value<'static>)>, Error> {
        let pair = if let Some(link) = requested.or_else(|| self.hdmi_link_originals.get(&conn)) {
            let (format, bpc) = self.hdmi_link_handles(conn)?;
            Some([
                (HDMI_FORMAT, format, property::Value::Unknown(link.format)),
                (HDMI_BPC, bpc, property::Value::Unknown(link.bpc)),
            ])
        } else {
            None
        };
        Ok(pair.into_iter().flatten())
    }

    pub(crate) fn crtc_prop_handle(
        &self,
        handle: crtc::Handle,
        name: &'static str,
    ) -> Result<property::Handle, Error> {
        self.crtcs
            .get(&handle)
            .ok_or(Error::UnknownCrtc(handle))?
            .get(name)
            .ok_or_else(|| Error::UnknownProperty {
                handle: handle.into(),
                name,
            })
            .copied()
    }

    pub(crate) fn plane_prop_handle(
        &self,
        handle: plane::Handle,
        name: &'static str,
    ) -> Result<property::Handle, Error> {
        self.planes
            .get(&handle)
            .ok_or(Error::UnknownPlane(handle))?
            .get(name)
            .ok_or_else(|| Error::UnknownProperty {
                handle: handle.into(),
                name,
            })
            .copied()
    }
}

#[derive(Debug)]
pub struct AtomicDrmDevice {
    pub(crate) fd: DrmDeviceFd,
    pub(crate) active: Arc<AtomicBool>,
    old_state: OldState,
    pub(crate) prop_mapping: Arc<RwLock<PropMapping>>,
    pub(crate) has_plane_color_pipeline: bool,
    pub(super) span: tracing::Span,
}

impl AtomicDrmDevice {
    pub fn new(fd: DrmDeviceFd, active: Arc<AtomicBool>, disable_connectors: bool) -> Result<Self, Error> {
        let span = info_span!("drm_atomic");

        // Opt into the color pipeline uAPI (kernel 6.19+) before the device state is
        // snapshotted, so that COLOR_PIPELINE shows up in the plane property mapping and in
        // the state restored on drop. With the capability enabled the kernel rejects setting
        // the (deprecated) COLOR_ENCODING/COLOR_RANGE plane properties, which smithay never
        // sets. SMITHAY_NO_PLANE_COLOR_PIPELINE serves as an escape hatch.
        let disable_color_pipeline = std::env::var("SMITHAY_NO_PLANE_COLOR_PIPELINE")
            .map(|x| {
                x == "1" || x.to_lowercase() == "true" || x.to_lowercase() == "yes" || x.to_lowercase() == "y"
            })
            .unwrap_or(false);
        let has_plane_color_pipeline = !disable_color_pipeline
            && drm_ffi::set_capability(
                fd.as_fd(),
                drm_ffi::DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE as u64,
                true,
            )
            .is_ok();

        let mut dev = AtomicDrmDevice {
            fd,
            active,
            old_state: (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            prop_mapping: Default::default(),
            has_plane_color_pipeline,
            span,
        };
        let _guard = dev.span.enter();
        debug!(
            "Plane color pipelines (drm_colorop) {}",
            if dev.has_plane_color_pipeline {
                "enabled"
            } else if disable_color_pipeline {
                "disabled by SMITHAY_NO_PLANE_COLOR_PIPELINE"
            } else {
                "not supported by the kernel"
            }
        );

        // Enumerate (and save) the current device state.
        let res_handles = dev.fd.resource_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading drm resources",
                dev: dev.fd.dev_path(),
                source,
            })
        })?;

        let planes = dev.fd.plane_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading planes",
                dev: dev.fd.dev_path(),
                source,
            })
        })?;

        let mut old_state = dev.old_state.clone();
        let mut mapping = dev.prop_mapping.write().unwrap();

        // This helper function takes a snapshot of the current device properties.
        // (everything in the atomic api is set via properties.)
        add_props(&dev.fd, res_handles.connectors(), &mut old_state.0)?;
        add_props(&dev.fd, res_handles.crtcs(), &mut old_state.1)?;
        add_props(&dev.fd, res_handles.framebuffers(), &mut old_state.2)?;
        add_props(&dev.fd, &planes, &mut old_state.3)?;

        // And because the mapping is not consistent across devices,
        // we also need to lookup the handle for a property name.
        // And we do this a fair bit, so lets cache that mapping.
        map_props(&dev.fd, res_handles.connectors(), &mut mapping.connectors)?;
        map_props(&dev.fd, res_handles.crtcs(), &mut mapping.crtcs)?;
        map_props(&dev.fd, &planes, &mut mapping.planes)?;

        dev.old_state = old_state;
        trace!("Mapping: {:#?}", mapping);

        drop(mapping);

        // If the user does not explicitly requests us to skip this,
        // we clear out the complete connector<->crtc mapping on device creation.
        //
        // The reason is, that certain operations may be racy otherwise. Surfaces can
        // exist on different threads: as a result, we cannot really enumerate the current state
        // (it might be changed on another thread during the enumeration). And commits can fail,
        // if e.g. a connector is already bound to another surface, which is difficult to analyse at runtime.
        //
        // An easy workaround is to set a known state on device creation, so we can only
        // run into these errors on our own and not because previous compositors left the device
        // in a funny state.
        if disable_connectors {
            debug!("Resetting drm device to known state");
            dev.reset_state()?;
        }

        drop(_guard);
        Ok(dev)
    }

    pub(super) fn reset_state(&self) -> Result<(), Error> {
        // reset state sets the connectors into a known state (all disabled),
        // for the same reasons we do this on device creation.
        //
        // We might end up with conflicting commit requirements, if we want to restore our state,
        // on top of the state the previous compositor left the device in.
        // This is because we do commits per surface and not per device, so we do a global
        // commit here, to fix any conflicts.
        let res_handles = self.fd.resource_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading drm resources",
                dev: self.fd.dev_path(),
                source,
            })
        })?;
        let plane_handles = self.fd.plane_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading drm plane resources",
                dev: self.fd.dev_path(),
                source,
            })
        })?;

        let mut prop_mapping = self.prop_mapping.write().unwrap();

        // Make sure the mapping is up to date
        prop_mapping.connectors.clear();
        map_props(&self.fd, res_handles.connectors(), &mut prop_mapping.connectors)?;

        // Disable all connectors (otherwise we might run into conflicting commits when restarting the rendering loop)
        let mut req = AtomicModeReq::new();
        for conn in res_handles.connectors() {
            for (prop, value) in connector_reset_properties(&prop_mapping, *conn)? {
                req.add_property(*conn, prop, value);
            }
        }
        // Disable all planes
        for plane in plane_handles {
            let prop = prop_mapping
                .plane_prop_handle(plane, "CRTC_ID")
                .expect("Unknown property CRTC_ID");
            req.add_property(plane, prop, property::Value::CRTC(None));

            let prop = prop_mapping
                .plane_prop_handle(plane, "FB_ID")
                .expect("Unknown property FB_ID");
            req.add_property(plane, prop, property::Value::Framebuffer(None));
        }
        // A crtc without a connector has no mode, we also need to reset that.
        // Otherwise the commit will not be accepted.
        for crtc in res_handles.crtcs() {
            let mode_prop = prop_mapping
                .crtc_prop_handle(*crtc, "MODE_ID")
                .expect("Unknown property MODE_ID");
            let active_prop = prop_mapping
                .crtc_prop_handle(*crtc, "ACTIVE")
                .expect("Unknown property ACTIVE");
            req.add_property(*crtc, active_prop, property::Value::Boolean(false));
            req.add_property(*crtc, mode_prop, property::Value::Unknown(0));
        }
        self.fd
            .atomic_commit(AtomicCommitFlags::ALLOW_MODESET, req)
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Failed to disable connectors",
                    dev: self.fd.dev_path(),
                    source,
                })
            })?;
        prop_mapping.hdmi_link_originals.clear();

        Ok(())
    }
}

fn connector_reset_properties(
    mapping: &PropMapping,
    conn: connector::Handle,
) -> Result<impl Iterator<Item = (property::Handle, property::Value<'static>)>, Error> {
    let crtc = (
        mapping.conn_prop_handle(conn, "CRTC_ID")?,
        property::Value::CRTC(None),
    );
    // A surface can be dropped while the device is inactive, when its own clear_state
    // cannot submit a commit. The connector still retains its VSIF property then, even
    // after detaching it from the CRTC. Clear it during this device-wide reset as well.
    let vsif = mapping
        .conn_prop_handle(conn, "NV_HDMI_VSIF_METADATA")
        .ok()
        .map(|prop| (prop, property::Value::Blob(0)));
    let link = mapping
        .hdmi_link_properties(conn, None)?
        .map(|(_, prop, value)| (prop, value));
    Ok(std::iter::once(crtc).chain(vsif).chain(link))
}

impl Drop for AtomicDrmDevice {
    fn drop(&mut self) {
        if self.active.load(Ordering::SeqCst) {
            let _guard = self.span.enter();

            // Here we restore the card/tty's to it's previous state.
            // In case e.g. getty was running on the tty sets the correct framebuffer again,
            // so that getty will be visible.
            // We do exit correctly if this fails, but the user will be presented with
            // a black screen if no display handler takes control again.

            // create an atomic mode request consisting of all properties we captured on creation.
            // TODO, check current connector status and remove deactivated connectors from this req.

            debug!("Device still active, trying to restore previous state");
            let mut req = AtomicModeReq::new();
            fn add_multiple_props<T: ResourceHandle>(
                req: &mut AtomicModeReq,
                old_state: &[(T, PropertyValueSet)],
            ) {
                for (handle, set) in old_state {
                    let (prop_handles, values) = set.as_props_and_values();
                    for (&prop_handle, &val) in prop_handles.iter().zip(values.iter()) {
                        req.add_raw_property((*handle).into(), prop_handle, val);
                    }
                }
            }

            add_multiple_props(&mut req, &self.old_state.0);
            add_multiple_props(&mut req, &self.old_state.1);
            add_multiple_props(&mut req, &self.old_state.2);
            add_multiple_props(&mut req, &self.old_state.3);

            trace!("Previous state: {:?}", req);
            if let Err(err) = self.fd.atomic_commit(AtomicCommitFlags::ALLOW_MODESET, req) {
                error!("Failed to restore previous state. Error: {}", err);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;

    #[test]
    fn device_reset_clears_latched_vsif_after_inactive_surface_drop() {
        let conn = connector::Handle::from(NonZeroU32::new(10).unwrap());
        let crtc_prop = property::Handle::from(NonZeroU32::new(20).unwrap());
        let vsif_prop = property::Handle::from(NonZeroU32::new(21).unwrap());
        let mut mapping = PropMapping::default();
        mapping.connectors.insert(
            conn,
            HashMap::from([
                ("CRTC_ID".into(), crtc_prop),
                ("NV_HDMI_VSIF_METADATA".into(), vsif_prop),
            ]),
        );

        let properties = connector_reset_properties(&mapping, conn)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(
            properties,
            [
                (crtc_prop, property::Value::CRTC(None)),
                (vsif_prop, property::Value::Blob(0)),
            ]
        );
    }

    #[test]
    fn device_reset_restores_only_committed_hdmi_links() {
        let conn = connector::Handle::from(NonZeroU32::new(10).unwrap());
        let prop = |id| property::Handle::from(NonZeroU32::new(id).unwrap());
        let mut mapping = PropMapping::default();
        mapping.connectors.insert(
            conn,
            HashMap::from([
                ("CRTC_ID".into(), prop(20)),
                (HDMI_FORMAT.into(), prop(21)),
                (HDMI_BPC.into(), prop(22)),
            ]),
        );
        let reset = |mapping: &PropMapping| {
            connector_reset_properties(mapping, conn)
                .unwrap()
                .collect::<Vec<_>>()
        };
        assert_eq!(reset(&mapping), [(prop(20), property::Value::CRTC(None))]);

        // A surface dropped on an inactive VT cannot restore the link itself.
        let original = HdmiLinkValues { format: 51, bpc: 37 };
        mapping.hdmi_link_originals.insert(conn, original);
        assert_eq!(
            reset(&mapping),
            [
                (prop(20), property::Value::CRTC(None)),
                (prop(21), property::Value::Unknown(51)),
                (prop(22), property::Value::Unknown(37)),
            ]
        );
        // Building a reset request does not consume the saved values.
        assert_eq!(mapping.hdmi_link_originals[&conn], original);
        mapping.connectors.get_mut(&conn).unwrap().remove(HDMI_FORMAT);
        assert!(connector_reset_properties(&mapping, conn).is_err());
        assert_eq!(mapping.hdmi_link_originals[&conn], original);
    }

    #[test]
    fn device_reset_does_not_require_vsif_support() {
        let conn = connector::Handle::from(NonZeroU32::new(10).unwrap());
        let crtc_prop = property::Handle::from(NonZeroU32::new(20).unwrap());
        let mut mapping = PropMapping::default();
        mapping
            .connectors
            .insert(conn, HashMap::from([("CRTC_ID".into(), crtc_prop)]));

        let properties = connector_reset_properties(&mapping, conn)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(properties, [(crtc_prop, property::Value::CRTC(None))]);
    }
}

// Add all properties of given handles to a given drm resource type to state.
// You may use this to snapshot the current state of the drm device (fully or partially).
fn add_props<D, T>(fd: &D, handles: &[T], state: &mut Vec<(T, PropertyValueSet)>) -> Result<(), Error>
where
    D: DevPath + ControlDevice,
    T: ResourceHandle,
{
    let iter = handles.iter().map(|x| (x, fd.get_properties(*x)));
    if let Some(len) = iter.size_hint().1 {
        state.reserve_exact(len)
    }

    iter.map(|(x, y)| (*x, y))
        .try_for_each(|(x, y)| match y {
            Ok(y) => {
                state.push((x, y));
                Ok(())
            }
            Err(err) => Err(err),
        })
        .map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error reading properties",
                dev: fd.dev_path(),
                source,
            })
        })
}

/// Create a mapping of property names and handles for given handles of a given drm resource type.
/// You may use this to easily lookup properties by name instead of going through this procedure manually.
pub(in crate::backend::drm) fn map_props<D, T>(
    fd: &D,
    handles: &[T],
    mapping: &mut HashMap<T, HashMap<String, property::Handle>>,
) -> Result<(), Error>
where
    D: DevPath + ControlDevice,
    T: ResourceHandle + Eq + std::hash::Hash,
{
    handles
        .iter()
        .map(|x| (x, fd.get_properties(*x)))
        .try_for_each(|(handle, props)| {
            let mut map = HashMap::new();
            match props {
                Ok(props) => {
                    let (prop_handles, _) = props.as_props_and_values();
                    for prop in prop_handles {
                        if let Ok(info) = fd.get_property(*prop) {
                            let name = info.name().to_string_lossy().into_owned();
                            map.insert(name, *prop);
                        }
                    }
                    mapping.insert(*handle, map);
                    Ok(())
                }
                Err(err) => Err(err),
            }
        })
        .map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error reading properties",
                dev: fd.dev_path(),
                source,
            })
        })
}
