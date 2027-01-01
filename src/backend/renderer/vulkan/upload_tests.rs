//! Memory layout checks and Vulkan upload, readback and staging lifetime tests.

use super::*;

fn renderer() -> Option<VulkanRenderer> {
    static LOGGING: std::sync::Once = std::sync::Once::new();
    LOGGING.call_once(|| {
        let _ = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_test_writer()
            .try_init();
    });
    super::descriptor_pool_tests::renderer()
}

#[test]
fn memory_formats_match_fourcc_layouts() {
    use crate::backend::allocator::format::{get_bpp, has_alpha};

    for &format in format::MEM_FORMATS {
        let mapping = format::get_format_mapping(format).unwrap();
        assert_eq!(mapping.has_alpha, has_alpha(format), "{format:?}");
        assert_eq!(
            format::bytes_per_pixel(format).unwrap() * 8,
            get_bpp(format).unwrap()
        );
    }
    for (format, vk) in [
        (Fourcc::Abgr16161616f, vk::Format::R16G16B16A16_SFLOAT),
        (Fourcc::Xbgr16161616f, vk::Format::R16G16B16A16_SFLOAT),
        #[cfg(target_endian = "little")]
        (Fourcc::Abgr2101010, vk::Format::A2B10G10R10_UNORM_PACK32),
        #[cfg(target_endian = "little")]
        (Fourcc::Xbgr2101010, vk::Format::A2B10G10R10_UNORM_PACK32),
        #[cfg(target_endian = "little")]
        (Fourcc::Argb2101010, vk::Format::A2R10G10B10_UNORM_PACK32),
        #[cfg(target_endian = "little")]
        (Fourcc::Xrgb2101010, vk::Format::A2R10G10B10_UNORM_PACK32),
    ] {
        assert!(format::MEM_FORMATS.contains(&format));
        assert_eq!(format::get_format_mapping(format).unwrap().vk, vk);
    }
}

#[test]
fn memory_layout_checks_whole_rows_and_pointer_limits() {
    let size = (3, 2).into();
    let format = Fourcc::Abgr16161616f;
    let layout = MemoryLayout::new(format, size, None).unwrap();
    assert_eq!((layout.stride, layout.len), (24, 48));
    assert!(Upload::new(&[0; 47], layout).is_err());
    assert!(Upload::new(&[0; 49], layout).is_ok());
    assert_eq!(MemoryLayout::new(format, size, Some(29)).unwrap().len, 53);
    for stride in [0, 23, isize::MAX as usize, usize::MAX] {
        assert!(MemoryLayout::new(format, size, Some(stride)).is_err());
    }
    for (w, h) in [(0, 2), (1, 0), (-1, 1), (3, -1), (i32::MAX, i32::MAX)] {
        let mut invalid = size;
        invalid.w = w;
        invalid.h = h;
        assert!(MemoryLayout::new(format, invalid, None).is_err());
    }
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        MemoryLayout::new(format, (16384, 16384).into(), None)
            .unwrap()
            .len,
        1 << 31
    );
    for (x, y, w, h) in [
        (0, 0, 0, 1),
        (-1, 1, 2, 1),
        (2, 1, 1, 2),
        (i32::MAX, 0, 1, 1),
        (0, 1, 1, i32::MAX),
    ] {
        assert!(matches!(
            check_region(size, Rectangle::new((x, y).into(), (w, h).into())),
            Err(VulkanError::OutOfBounds)
        ));
    }
}

#[cfg(feature = "wayland_frontend")]
#[test]
fn shm_checks_offset_stride_and_last_row_before_access() {
    use crate::wayland::shm::BufferData;
    let pool = [0u8; 56];
    let data = BufferData {
        offset: 3,
        width: 3,
        height: 2,
        stride: 29,
        format: wayland_server::protocol::wl_shm::Format::Abgr16161616f,
    };
    // SAFETY: pool lives throughout the test.
    let upload = unsafe { Upload::from_shm(pool.as_ptr(), pool.len(), &data) }.unwrap();
    assert_eq!(upload.ptr, pool[3..].as_ptr());
    assert_eq!(upload.layout.len, 53);
    for invalid in [
        BufferData { offset: -1, ..data },
        BufferData { offset: 4, ..data },
        BufferData { width: -1, ..data },
        BufferData { height: 0, ..data },
        BufferData { stride: -1, ..data },
        BufferData { stride: 23, ..data },
        BufferData {
            stride: i32::MAX,
            height: i32::MAX,
            ..data
        },
    ] {
        assert!(matches!(
            unsafe { Upload::from_shm(pool.as_ptr(), pool.len(), &invalid) },
            Err(VulkanError::UnexpectedSize)
        ));
    }
}

#[test]
fn damaged_rows_share_one_submission_and_preserve_stride() {
    let Some(mut renderer) = renderer() else { return };
    let size = Size::from((16, 8));
    let initial = [0, 0, 0, 255].repeat(16 * 8);
    let texture = renderer
        .import_memory(&initial, Fourcc::Abgr8888, size, false)
        .unwrap();
    let mut data = vec![0xDD; 20 * 8 * 4];
    for y in 0..8 {
        data[y * 80..y * 80 + 64].copy_from_slice(&initial[y * 64..(y + 1) * 64]);
    }
    let damage = [
        Rectangle::new((-1, 1).into(), (4, 2).into()),
        Rectangle::new((1, 2).into(), (3, 2).into()),
        Rectangle::new((13, 6).into(), (5, 3).into()),
    ];
    let mut expected = initial;
    for rect in damage {
        let rect = rect.intersection(Rectangle::from_size(size)).unwrap();
        for y in rect.loc.y..rect.loc.y + rect.size.h {
            for x in rect.loc.x..rect.loc.x + rect.size.w {
                let pixel = [x as u8 * 10, y as u8 * 20, 55, 255];
                let source = (y as usize * 20 + x as usize) * 4;
                data[source..source + 4].copy_from_slice(&pixel);
                let dest = (y as usize * 16 + x as usize) * 4;
                expected[dest..dest + 4].copy_from_slice(&pixel);
            }
        }
    }
    let layout = MemoryLayout::new(Fourcc::Abgr8888, size, Some(80)).unwrap();
    let before = renderer.timeline_point;
    renderer
        .upload_memory(&texture, Upload::new(&data, layout).unwrap(), &damage)
        .unwrap();
    assert_eq!(renderer.timeline_point, before + 1);
    let mapping = renderer
        .copy_texture(&texture, Rectangle::from_size(size), Fourcc::Abgr8888)
        .unwrap();
    assert_eq!(renderer.map_texture(&mapping).unwrap(), expected);

    let before = renderer.timeline_point;
    let outside = Rectangle::new((20, 20).into(), (2, 2).into());
    renderer
        .upload_memory(&texture, Upload::new(&data, layout).unwrap(), &[outside])
        .unwrap();
    assert_eq!(renderer.timeline_point, before);
}

#[test]
fn memory_roundtrip_preserves_all_bits_and_partial_rows() {
    use crate::backend::renderer::TextureMapping;
    let Some(mut renderer) = renderer() else { return };
    let formats = renderer.mem_formats().collect::<Vec<_>>();
    tracing::info!(
        device = renderer.physical_device().name(),
        ?formats,
        "Testing Vulkan memory formats"
    );
    for &format in format::MEM_FORMATS {
        assert_eq!(
            formats.contains(&format),
            renderer.formats[&format].optimal_max_extent.is_some()
        );
    }
    let size = (5, 4).into();
    let full = Rectangle::from_size(size);
    let region = Rectangle::new((1, 1).into(), (3, 2).into());
    for format in formats {
        let bpp = format::bytes_per_pixel(format).unwrap();
        let len = 20 * bpp;
        let mut initial = (0..len + 1).map(|i| (i * 37) as u8).collect::<Vec<_>>();
        if bpp == 8 {
            // Negative zero, a subnormal, a NaN payload and positive infinity must be bit-exact.
            initial[..8].copy_from_slice(&[0, 0x80, 1, 0, 0x35, 0x7e, 0, 0x7c]);
        }
        let updated = (0..len).map(|i| (255 - i) as u8).collect::<Vec<_>>();
        assert!(matches!(
            renderer.import_memory(&initial[..len - 1], format, size, false),
            Err(VulkanError::UnexpectedSize)
        ));
        let texture = renderer.import_memory(&initial, format, size, true).unwrap();
        assert!(renderer.can_read_texture(&texture).unwrap());
        assert!(texture.is_y_inverted());
        assert_eq!(
            texture.0.has_alpha,
            format::get_format_mapping(format).unwrap().has_alpha
        );
        let before = renderer.timeline_point;
        assert!(matches!(
            renderer.update_memory(&texture, &updated[..len - 1], region),
            Err(VulkanError::UnexpectedSize)
        ));
        let overflow = Rectangle::new((i32::MAX, 1).into(), (2, 1).into());
        assert!(matches!(
            renderer.update_memory(&texture, &updated, overflow),
            Err(VulkanError::OutOfBounds)
        ));
        assert!(matches!(
            renderer.copy_texture(&texture, overflow, format),
            Err(VulkanError::OutOfBounds)
        ));
        assert_eq!(renderer.timeline_point, before);

        renderer.update_memory(&texture, &updated, region).unwrap();
        let mut expected = initial[..len].to_vec();
        let mut cropped = Vec::new();
        for start in [6 * bpp, 11 * bpp] {
            let bytes = &updated[start..start + 3 * bpp];
            expected[start..start + bytes.len()].copy_from_slice(bytes);
            cropped.extend_from_slice(bytes);
        }
        for (rect, pixels) in [(full, expected), (region, cropped)] {
            let mapping = renderer.copy_texture(&texture, rect, format).unwrap();
            assert_eq!(TextureMapping::format(&mapping), format);
            assert_eq!(mapping.size(), rect.size);
            assert!(mapping.flipped());
            let first = renderer.map_texture(&mapping).unwrap();
            assert_eq!(first, pixels, "{format:?}");
            assert_eq!(renderer.map_texture(&mapping).unwrap(), first);
        }
    }
}

#[cfg(feature = "wayland_frontend")]
#[test]
fn shm_padded_half_float_rows_upload_only_damaged_texels() {
    use crate::wayland::shm::{BufferData, fourcc_to_shm_format};
    let Some(mut renderer) = renderer() else { return };
    let format = Fourcc::Abgr16161616f;
    let wl_format = fourcc_to_shm_format(format).unwrap();
    if !renderer.shm_formats().any(|f| f == wl_format) {
        return;
    }
    let data = BufferData {
        offset: 3,
        width: 3,
        height: 2,
        stride: 29,
        format: wl_format,
    };
    let mut pool = [0xDDu8; 56];
    let mut expected = [0u8; 48];
    for (i, byte) in expected.iter_mut().enumerate() {
        *byte = i as u8;
        pool[3 + i / 24 * 29 + i % 24] = *byte;
    }
    // SAFETY: the pool stays alive and is only modified between uploads.
    let source = unsafe { Upload::from_shm(pool.as_ptr(), pool.len(), &data) }.unwrap();
    let texture = renderer.create_memory_texture(source, false).unwrap();
    pool.fill(0x91);
    let source = unsafe { Upload::from_shm(pool.as_ptr(), pool.len(), &data) }.unwrap();
    let damage = [
        Rectangle::new((1, 0).into(), (1, 1).into()),
        Rectangle::new((2, 1).into(), (i32::MAX, 1).into()),
        Rectangle::new((1, 1).into(), (0, 1).into()),
    ];
    renderer.upload_memory(&texture, source, &damage).unwrap();
    expected[8..16].fill(0x91);
    expected[40..].fill(0x91);
    let mapping = renderer
        .copy_texture(&texture, Rectangle::from_size(texture.size()), format)
        .unwrap();
    assert_eq!(renderer.map_texture(&mapping).unwrap(), expected);
}

#[test]
fn high_precision_readback_respects_channel_order_and_opaque_alpha() {
    let Some(mut renderer) = renderer() else { return };
    let size = (1, 1).into();
    let full = Rectangle::from_size(size);
    // R = 1, G = 1/3, B = 0, A = 2/3 in each packed channel order.
    let abgr = (1023u32 | (341 << 10) | (2 << 30)).to_le_bytes();
    let argb = ((1023u32 << 20) | (341 << 10) | (2 << 30)).to_le_bytes();
    // R = 2, G = -1, B = 1, A = 0. Leave out-of-range components intact until conversion.
    let half = [0x00, 0x40, 0x00, 0xbc, 0x00, 0x3c, 0x00, 0x00];
    for (alpha, opaque, pixel, rgba) in [
        (
            Fourcc::Abgr2101010,
            Fourcc::Xbgr2101010,
            &abgr[..],
            [255, 85, 0, 170],
        ),
        (
            Fourcc::Argb2101010,
            Fourcc::Xrgb2101010,
            &argb[..],
            [255, 85, 0, 170],
        ),
        (
            Fourcc::Abgr16161616f,
            Fourcc::Xbgr16161616f,
            &half[..],
            [255, 0, 255, 0],
        ),
        (
            Fourcc::Abgr8888,
            Fourcc::Xbgr8888,
            &[7, 17, 37, 41][..],
            [7, 17, 37, 41],
        ),
    ] {
        for format in [alpha, opaque] {
            if !renderer.mem_formats().any(|f| f == format) {
                continue;
            }
            let texture = renderer.import_memory(pixel, format, size, false).unwrap();
            let mut expected = pixel.to_vec();
            let mut rgba = rgba;
            if format == opaque {
                match format {
                    Fourcc::Xbgr16161616f => expected[6..].copy_from_slice(&[0, 0x3c]),
                    Fourcc::Xbgr8888 => expected[3] = 255,
                    _ => expected[3] |= 0xc0,
                }
                rgba[3] = 255;
            }
            let mapping = renderer.copy_texture(&texture, full, alpha).unwrap();
            let first = renderer.map_texture(&mapping).unwrap();
            assert_eq!(renderer.map_texture(&mapping).unwrap(), first);
            assert_eq!(first, expected, "{format:?}");
            if texture.0.readback.contains(vk::FormatFeatureFlags::BLIT_SRC)
                && renderer.formats[&Fourcc::Abgr8888].blit_dst_max_extent.is_some()
            {
                let converted = renderer.copy_texture(&texture, full, Fourcc::Abgr8888).unwrap();
                assert_eq!(renderer.map_texture(&converted).unwrap(), rgba, "{format:?}");
            }
        }
    }
}

#[test]
fn flipped_opaque_half_float_samples_once_into_an_offscreen_framebuffer() {
    use crate::backend::renderer::{Frame, TextureMapping};
    let Some(mut renderer) = renderer() else { return };
    let src = Fourcc::Xbgr16161616f;
    let dst = Fourcc::Abgr16161616f;
    if !renderer.mem_formats().any(|f| f == src) || !renderer.formats[&dst].optimal_render {
        return;
    }
    let red = [0, 0x3c, 0, 0, 0, 0, 0, 0];
    let blue = [0, 0, 0, 0, 0, 0x3c, 0, 0];
    let size = (1, 2).into();
    let texture = renderer
        .import_memory(&[red, blue].concat(), src, size, true)
        .unwrap();
    let mut target = renderer.create_buffer(dst, size).unwrap();
    let mut fb = renderer.bind(&mut target).unwrap();
    let mut frame = renderer
        .render(&mut fb, (1, 2).into(), Transform::Normal)
        .unwrap();
    let rect = Rectangle::from_size((1, 2).into());
    frame
        .render_texture_from_to(
            &texture,
            Rectangle::from_size((1., 2.).into()),
            rect,
            &[rect],
            &[],
            Transform::Normal,
            1.,
        )
        .unwrap();
    frame.finish().unwrap().wait().unwrap();
    let mapping = renderer
        .copy_framebuffer(&fb, Rectangle::from_size(size), dst)
        .unwrap();
    assert!(!mapping.flipped());
    let mut expected = [blue, red].concat();
    expected[7] = 0x3c;
    expected[15] = 0x3c;
    assert_eq!(renderer.map_texture(&mapping).unwrap(), expected);
}

#[cfg(target_endian = "little")]
#[test]
fn packed_dmabuf_readback_matches_framebuffer_and_imported_texture() {
    use crate::backend::{
        allocator::{
            Allocator, Modifier,
            dmabuf::AsDmabuf,
            vulkan::{ImageUsageFlags, VulkanAllocator},
        },
        renderer::Frame,
    };
    let Some(mut renderer) = renderer() else { return };
    let format = DrmFormat {
        code: Fourcc::Abgr2101010,
        modifier: Modifier::Linear,
    };
    let usage = ImageUsageFlags::COLOR_ATTACHMENT
        | ImageUsageFlags::SAMPLED
        | ImageUsageFlags::TRANSFER_SRC
        | ImageUsageFlags::TRANSFER_DST;
    let mut allocator = VulkanAllocator::new(renderer.physical_device(), usage).unwrap();
    if !allocator.is_format_supported(format, usage)
        || !renderer.dmabuf_render_formats.contains(&format)
        || !renderer.dmabuf_texture_formats.contains(&format)
    {
        tracing::warn!("Skipping unsupported linear ABGR2101010 dmabuf");
        return;
    }
    let image = allocator
        .create_buffer(8, 4, format.code, &[format.modifier])
        .unwrap();
    let mut dmabuf = image.export().unwrap();
    let mut fb = renderer.bind(&mut dmabuf).unwrap();
    let mut frame = renderer
        .render(&mut fb, (8, 4).into(), Transform::Normal)
        .unwrap();
    frame
        .clear(
            Color32F::new(1., 0., 0., 1.),
            &[Rectangle::from_size((8, 4).into())],
        )
        .unwrap();
    frame.finish().unwrap().wait().unwrap();
    let rect = Rectangle::new((3, 1).into(), (3, 2).into());
    let expected = 0xc00003ffu32.to_le_bytes().repeat(6);
    let mapping = renderer.copy_framebuffer(&fb, rect, format.code).unwrap();
    assert_eq!(renderer.map_texture(&mapping).unwrap(), expected);
    drop(fb);
    let texture = renderer.import_dmabuf(&dmabuf, None).unwrap();
    assert!(renderer.can_read_texture(&texture).unwrap());
    let mapping = renderer.copy_texture(&texture, rect, format.code).unwrap();
    assert_eq!(renderer.map_texture(&mapping).unwrap(), expected);

    let half = Fourcc::Abgr16161616f;
    if texture.0.readback.contains(vk::FormatFeatureFlags::BLIT_SRC)
        && renderer.formats[&half].blit_dst_max_extent.is_some()
    {
        let mapping = renderer.copy_texture(&texture, rect, half).unwrap();
        let red = [0, 0x3c, 0, 0, 0, 0, 0, 0x3c];
        assert_eq!(renderer.map_texture(&mapping).unwrap(), red.repeat(6));
    }
}

#[test]
fn missing_device_capabilities_reject_import_and_conversion_before_submission() {
    let Some(mut renderer) = renderer() else { return };
    let size = (1, 1).into();
    let format = Fourcc::Abgr16161616f;
    let texture = renderer
        .import_memory(&[0; 4], Fourcc::Abgr8888, size, false)
        .unwrap();
    let before = renderer.timeline_point;
    let info = renderer.formats.get_mut(&format).unwrap();
    info.optimal_max_extent = None;
    info.blit_dst_max_extent = None;
    assert!(!renderer.mem_formats().any(|f| f == format));
    assert!(matches!(
        renderer.import_memory(&[0; 8], format, size, false),
        Err(VulkanError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        renderer.copy_texture(&texture, Rectangle::from_size(size), format),
        Err(VulkanError::UnsupportedFormat(_))
    ));
    assert_eq!(renderer.timeline_point, before);
}

#[test]
fn staging_reuse_waits_for_completion_and_handles_growth() {
    let Some(mut renderer) = renderer() else { return };
    let pending = renderer.acquire_upload_buffer(64).unwrap();
    let pending_handle = pending.buffer;
    renderer.recycle_upload_buffer(1, pending);
    let available = renderer.acquire_upload_buffer(64).unwrap();
    assert_ne!(available.buffer, pending_handle);
    let available_handle = available.buffer;
    renderer.recycle_upload_buffer(0, available);
    let reused = renderer.acquire_upload_buffer(32).unwrap();
    assert_eq!(reused.buffer, available_handle);
    renderer.recycle_upload_buffer(0, reused);

    let larger = renderer.acquire_upload_buffer(128).unwrap();
    assert_eq!(larger.capacity, 128);
    assert_eq!(
        renderer.upload_buffers.len(),
        1,
        "discard only the completed smaller buffer"
    );
    renderer.recycle_upload_buffer(0, larger);

    let signal = vk::SemaphoreSignalInfo::default()
        .semaphore(renderer.device.timeline)
        .value(1);
    unsafe { renderer.device.raw.signal_semaphore(&signal) }.unwrap();
    renderer.timeline_point = 1;
    let completed = renderer.acquire_upload_buffer(64).unwrap();
    assert_eq!(
        completed.buffer, pending_handle,
        "prefer the smallest completed allocation"
    );
    renderer.recycle_upload_buffer(1, completed);
}

#[test]
fn staging_cache_is_bounded_and_released_with_renderer() {
    let Some(mut renderer) = renderer() else { return };
    let buffers = (0..MAX_CACHED_UPLOAD_BUFFERS + 2)
        .map(|_| renderer.acquire_upload_buffer(64).unwrap())
        .collect::<Vec<_>>();
    for buffer in buffers {
        renderer.recycle_upload_buffer(1, buffer);
    }
    assert_eq!(renderer.upload_buffers.len(), MAX_CACHED_UPLOAD_BUFFERS);
    renderer.cleanup();
    assert!(!renderer.device.cleanup.lock().unwrap().is_empty());
    let device = renderer.device.clone();
    drop(renderer);
    assert!(device.cleanup.lock().unwrap().is_empty());
}

#[test]
fn staging_cache_limits_retained_bytes() {
    let Some(mut renderer) = renderer() else { return };
    let capacity = MAX_CACHED_UPLOAD_BYTES / 3 + 4;
    let buffers = (0..3)
        .map(|_| renderer.acquire_upload_buffer(capacity).unwrap())
        .collect::<Vec<_>>();
    for buffer in buffers {
        renderer.recycle_upload_buffer(1, buffer);
    }
    assert_eq!(renderer.upload_buffers.len(), 2);
    assert!(
        renderer
            .upload_buffers
            .iter()
            .map(|(_, buffer)| buffer.capacity)
            .sum::<u64>()
            <= MAX_CACHED_UPLOAD_BYTES
    );
}

#[test]
fn short_upload_data_is_rejected_before_submission() {
    let Some(mut renderer) = renderer() else { return };
    let texture = renderer
        .import_memory(&[0; 16], Fourcc::Abgr8888, (2, 2).into(), false)
        .unwrap();
    let before = renderer.timeline_point;
    let full = Rectangle::from_size((2, 2).into());
    assert!(matches!(
        renderer.update_memory(&texture, &[0; 12], full),
        Err(VulkanError::UnexpectedSize)
    ));
    assert_eq!(renderer.timeline_point, before);
}
