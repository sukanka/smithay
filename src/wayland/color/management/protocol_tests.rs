//! Exercise the server over a socket pair with the Rust client backend. It can use the
//! protocol metadata directly, including core interfaces without C bindings.

use std::{
    ffi::CString,
    os::{
        fd::{OwnedFd, RawFd},
        unix::net::UnixStream,
    },
    sync::Arc,
};

use wayland_backend::{
    message,
    protocol::{
        Argument::{self, NewId, Object, Str, Uint},
        Message,
    },
    rs::client::{Backend, ObjectData, ObjectId},
};
use wayland_server::{
    Display,
    backend::{ClientData, GlobalId},
    protocol::{wl_compositor::WlCompositor, wl_output, wl_registry, wl_subcompositor::WlSubcompositor},
};

use super::*;
use crate::{
    output::{PhysicalProperties, Subpixel},
    wayland::{
        compositor::{CompositorClientState, CompositorHandler, CompositorState},
        output::OutputHandler,
    },
};

struct State {
    compositor: CompositorState,
    color: ColorManagementState,
}

crate::delegate_dispatch2!(State);

#[derive(Default)]
struct ClientState(CompositorClientState);
impl ClientData for ClientState {}

impl CompositorHandler for State {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().0
    }

    fn commit(&mut self, _: &WlSurface) {}
}

impl OutputHandler for State {}

impl ColorManagementHandler for State {
    fn color_management_state(&mut self) -> &mut ColorManagementState {
        &mut self.color
    }

    fn description_for_output(&mut self, _: &Output) -> ImageDescription {
        ImageDescription {
            transfer: TransferFunction::Hlg,
            ..ImageDescription::SRGB
        }
    }

    fn schedule_image_description_info(&mut self, _: WpImageDescriptionInfoV1, _: ImageDescription) {
        unreachable!()
    }
}

type Event = Message<ObjectId, OwnedFd>;

#[derive(Default)]
struct Events(Mutex<Vec<Event>>);

impl ObjectData for Events {
    fn event(self: Arc<Self>, _: &Backend, msg: Event) -> Option<Arc<dyn ObjectData>> {
        self.0.lock().unwrap().push(msg);
        None
    }

    fn destroyed(&self, _: ObjectId) {}
}

struct Test {
    display: Display<State>,
    state: State,
    client: Client,
    backend: Backend,
    events: Arc<Events>,
}

impl Test {
    fn new() -> Self {
        let display = Display::new().unwrap();
        let mut handle = display.handle();
        let state = State {
            compositor: CompositorState::new::<State>(&handle),
            color: ColorManagementState::new::<State, _>(
                &handle,
                [TransferFunction::St2084Pq, TransferFunction::Hlg],
                [Primaries::Srgb, Primaries::Bt2020],
                [Feature::SetLuminances],
                [],
                |_| true,
            ),
        };
        let (server, client) = UnixStream::pair().unwrap();
        Self {
            display,
            state,
            client: handle
                .insert_client(server, Arc::new(ClientState::default()))
                .unwrap(),
            backend: Backend::connect(client).unwrap(),
            events: Arc::default(),
        }
    }

    fn add_output(&self) -> (Output, GlobalId) {
        let output = Output::new(
            "test".into(),
            PhysicalProperties {
                size: (300, 200).into(),
                subpixel: Subpixel::Unknown,
                make: String::new(),
                model: String::new(),
                serial_number: String::new(),
            },
        );
        let id = output.create_global::<State>(&self.display.handle());
        (output, id)
    }

    fn request(
        &self,
        sender: &ObjectId,
        name: &str,
        args: impl IntoIterator<Item = Argument<ObjectId, RawFd>>,
    ) -> ObjectId {
        let (opcode, request) = sender
            .interface()
            .requests
            .iter()
            .enumerate()
            .find(|(_, r)| r.name == name)
            .unwrap();
        let mut msg = message!(sender.clone(), opcode as u16, []);
        let data = request.child_interface.map(|_| {
            msg.args.push(NewId(ObjectId::null()));
            self.events.clone() as Arc<dyn ObjectData>
        });
        msg.args.extend(args);
        self.backend.send_request(msg, data, None).unwrap()
    }

    fn roundtrip(&mut self) -> Vec<Event> {
        let sync = self.request(&self.backend.display_id(), "sync", []);
        self.backend.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        self.backend.prepare_read().unwrap().read().unwrap();
        let mut events = std::mem::take(&mut *self.events.0.lock().unwrap());
        assert_eq!(events.pop().unwrap().sender_id, sync);
        events
    }

    fn bind<I: Resource>(&mut self, version: u32) -> ObjectId {
        let registry = self.request(&self.backend.display_id(), "get_registry", []);
        let interface = I::interface();
        let name = self
            .roundtrip()
            .iter()
            .find_map(|event| match event.args.as_slice() {
                [Uint(name), Str(Some(iface)), _]
                    if event.sender_id == registry && iface.as_bytes() == interface.name.as_bytes() =>
                {
                    Some(*name)
                }
                _ => None,
            })
            .unwrap();
        let msg = message!(
            registry,
            wl_registry::REQ_BIND_OPCODE,
            [
                Uint(name),
                Str(Some(Box::new(CString::new(interface.name).unwrap()))),
                Uint(version),
                NewId(ObjectId::null()),
            ]
        );
        let id = self
            .backend
            .send_request(msg, Some(self.events.clone()), Some((interface, version)))
            .unwrap();
        self.roundtrip(); // Drain the initial state, including wl_output.done.
        id
    }

    fn resource<I: Resource + 'static>(&self, id: &ObjectId) -> I {
        self.client
            .object_from_protocol_id(&self.display.handle(), id.protocol_id())
            .unwrap()
    }
}

fn assert_failed(events: &[Event], image: ObjectId, cause: wp_image_description_v1::Cause) {
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].sender_id, image);
    assert_eq!(events[0].opcode, wp_image_description_v1::EVT_FAILED_OPCODE);
    assert_eq!(events[0].args[0], Uint(cause as u32));
}

#[test]
fn pq_ignores_max_lum_in_either_request_order() {
    let mut test = Test::new();
    let manager = test.bind::<WpColorManagerV1>(3);
    let pq = Uint(TransferFunction::St2084Pq as u32);
    for (tf_first, max_lum) in [(false, 0), (true, 1), (false, 600), (true, u32::MAX)] {
        let params = test.request(&manager, "create_parametric_creator", []);
        if tf_first {
            test.request(&params, "set_tf_named", [pq.clone()]);
        }
        test.request(
            &params,
            "set_luminances",
            [Uint(20_050), Uint(max_lum), Uint(203)],
        );
        if !tf_first {
            test.request(&params, "set_tf_named", [pq.clone()]);
        }
        test.request(&params, "set_primaries_named", [Uint(Primaries::Bt2020 as u32)]);
        let image = test.request(&params, "create", []);
        assert_eq!(
            test.roundtrip(),
            [message!(
                image,
                wp_image_description_v1::EVT_READY2_OPCODE,
                [Uint(0), Uint(1)]
            )]
        );
    }
    let [desc] = test.state.color.identities.as_slice() else {
        panic!("ignored maxima changed identity")
    };
    assert_eq!(desc.luminances, Some((20_050, 10_002, 203)));
    assert_eq!(desc.max_luminance(), 10_002);
    assert_eq!(desc.max_cll, None);
    assert_eq!(desc.mastering_luminance, None);
    let mastered = ImageDescription {
        mastering_luminance: Some((50, 1_000)),
        ..*desc
    };
    assert_eq!(mastered.max_luminance(), 1_000);
    assert_eq!(
        ImageDescription {
            max_cll: Some(800),
            ..mastered
        }
        .max_luminance(),
        800
    );

    // The extended-target-volume check also uses the effective maximum.
    let params = test.request(&manager, "create_parametric_creator", []);
    test.request(&params, "set_tf_named", [pq]);
    test.request(
        &params,
        "set_luminances",
        [Uint(20_050), Uint(u32::MAX), Uint(10_003)],
    );
    test.request(&params, "set_primaries_named", [Uint(Primaries::Bt2020 as u32)]);
    let image = test.request(&params, "create", []);
    assert_failed(
        &test.roundtrip(),
        image,
        wp_image_description_v1::Cause::Unsupported,
    );
}

#[test]
fn output_change_finishes_each_supported_binding_once() {
    let mut test = Test::new();
    let (output, _) = test.add_output();
    let manager = test.bind::<WpColorManagerV1>(1);
    let v1 = test.bind::<WlOutput>(1);
    let v2 = test.bind::<WlOutput>(2);
    let a = test.request(&manager, "get_output", [Object(v1)]);
    let b = test.request(&manager, "get_output", [Object(v2.clone())]);
    let c = test.request(&manager, "get_output", [Object(v2.clone())]);
    assert!(test.roundtrip().is_empty());
    test.state.color.output_description_changed(&output);
    let changed = wp_color_management_output_v1::EVT_IMAGE_DESCRIPTION_CHANGED_OPCODE;
    assert_eq!(
        test.roundtrip(),
        [
            message!(a, changed, []),
            message!(b, changed, []),
            message!(c, changed, []),
            message!(v2, wl_output::EVT_DONE_OPCODE, []),
        ]
    );
}

#[test]
fn color_output_follows_the_original_global() {
    let mut test = Test::new();
    let (output, global) = test.add_output();
    let manager = test.bind::<WpColorManagerV1>(3);
    let wl_output = test.bind::<WlOutput>(4);
    let color = test.request(&manager, "get_output", [Object(wl_output.clone())]);
    test.request(&wl_output, "release", []);
    let image = test.request(&color, "get_image_description", []);
    assert_eq!(
        test.roundtrip(),
        [message!(
            image.clone(),
            wp_image_description_v1::EVT_READY2_OPCODE,
            [Uint(0), Uint(1)]
        )]
    );
    let image = test.resource::<WpImageDescriptionV1>(&image);
    let changed = wp_color_management_output_v1::EVT_IMAGE_DESCRIPTION_CHANGED_OPCODE;
    test.state.color.output_description_changed(&output);
    assert_eq!(test.roundtrip(), [message!(color.clone(), changed, [])]);

    let handle = test.display.handle();
    handle.disable_global::<State>(global.clone());
    test.roundtrip(); // Drain wl_registry.global_remove.
    test.state.color.output_description_changed(&output);
    let failed = test.request(&color, "get_image_description", []);
    assert_failed(
        &test.roundtrip(),
        failed,
        wp_image_description_v1::Cause::NoOutput,
    );

    handle.remove_global::<State>(global);
    output.create_global::<State>(&handle);
    let binding = test.bind::<WlOutput>(4);
    let new = test.request(&manager, "get_output", [Object(binding.clone())]);
    let failed = test.request(&color, "get_image_description", []);
    assert_failed(
        &test.roundtrip(),
        failed,
        wp_image_description_v1::Cause::NoOutput,
    );
    test.state.color.output_description_changed(&output);
    assert_eq!(
        test.roundtrip(),
        [
            message!(new, changed, []),
            message!(binding, wl_output::EVT_DONE_OPCODE, [])
        ]
    );
    assert_eq!(
        image
            .data::<ImageDescriptionData>()
            .unwrap()
            .description()
            .unwrap()
            .transfer,
        TransferFunction::Hlg
    );
}

#[test]
fn removed_global_is_inert_even_with_a_live_binding() {
    let mut test = Test::new();
    let (output, global) = test.add_output();
    let manager = test.bind::<WpColorManagerV1>(1);
    let binding = test.bind::<WlOutput>(4);
    let color = test.request(&manager, "get_output", [Object(binding.clone())]);
    test.roundtrip();
    test.display.handle().remove_global::<State>(global);
    test.roundtrip(); // Drain wl_registry.global_remove.

    // A get_output already in flight can still refer to the old binding.
    let late = test.request(&manager, "get_output", [Object(binding)]);
    test.state.color.output_description_changed(&output);
    for obj in [color, late] {
        let image = test.request(&obj, "get_image_description", []);
        assert_failed(&test.roundtrip(), image, wp_image_description_v1::Cause::NoOutput);
        test.request(&obj, "destroy", []);
    }
    assert!(test.roundtrip().is_empty());
    assert!(test.state.color.output_objects.is_empty());
}

#[test]
fn tree_feedback_shares_per_surface_deduplication() {
    let mut test = Test::new();
    let manager = test.bind::<WpColorManagerV1>(2);
    let compositor = test.bind::<WlCompositor>(5);
    let subcompositor = test.bind::<WlSubcompositor>(1);
    let root = test.request(&compositor, "create_surface", []);
    let child = test.request(&compositor, "create_surface", []);
    test.request(
        &subcompositor,
        "get_subsurface",
        [Object(child.clone()), Object(root.clone())],
    );
    let a = test.request(&manager, "get_surface_feedback", [Object(root.clone())]);
    let b = test.request(&manager, "get_surface_feedback", [Object(child)]);
    test.roundtrip();
    let root = test.resource::<WlSurface>(&root);
    let desc = ImageDescription::SRGB;
    let changed = wp_color_management_surface_feedback_v1::EVT_PREFERRED_CHANGED2_OPCODE;
    test.state.color.preferred_changed(&root, desc);
    assert_eq!(test.roundtrip(), [message!(a, changed, [Uint(0), Uint(1)])]);
    test.state.color.preferred_changed_for_tree(&root, desc);
    assert_eq!(test.roundtrip(), [message!(b, changed, [Uint(0), Uint(1)])]);
    test.state.color.preferred_changed_for_tree(&root, desc);
    assert!(test.roundtrip().is_empty());
}
