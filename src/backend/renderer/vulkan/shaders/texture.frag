#version 450

layout(push_constant) uniform PushConstants {
    vec4 mat_pos;
    vec4 pos_off_rect;
    vec4 rect_size_misc; // rect size w, h; alpha; tint
    vec4 mat_uv;
    vec4 uv_off;
    vec4 color;
} data;

layout(set = 0, binding = 0) uniform sampler2D tex;

// Per-draw color blend parameters; all zeroes means passthrough. See `ColorBlendParams`
// in the renderer for the layout and field semantics. The `niri_blend` implementation is
// ported from niri's hdr.frag and must be kept in sync with it (and with the CPU
// `srgb_to_pq` counterpart).
layout(std140, set = 1, binding = 0) uniform NiriBlend {
    float niri_hdr_pq;
    float niri_ref_lum_scale;
    float niri_hdr_ref_scale;
    float niri_linear;
    float niri_linear_scale;
    float niri_linear_to_ref;
    float niri_hdr_to_sdr;
    float niri_pq_gamut;
    float niri_use_gamut;
    float niri_tonemap;
    float niri_tm_v;
    float niri_tm_ref_scale;
    float niri_tm_out_scale;
    float niri_linear_target;
    float niri_encode_pq;
    float niri_hlg_scale;
    mat3 niri_gamut;
};

layout(location = 0) in vec2 v_coords;
layout(location = 0) out vec4 out_color;

// Reference-white gain can take LMS above 10,000 cd/m². Extend ST 2084 through
// the ICtCp round trip, limiting only actual PQ input and output signals to [0, 1].
vec3 niri_pq_encode_extended(vec3 lin) {
    const float pq_m1 = 0.1593017578125;
    const float pq_m2 = 78.84375;
    const float pq_c1 = 0.8359375;
    const float pq_c2 = 18.8515625;
    const float pq_c3 = 18.6875;
    vec3 y = pow(max(lin, 0.0), vec3(pq_m1));
    return pow((pq_c1 + pq_c2 * y) / (1.0 + pq_c3 * y), vec3(pq_m2));
}

vec3 niri_pq_inv_eotf(vec3 lin) {
    return niri_pq_encode_extended(min(lin, 1.0));
}

vec3 niri_pq_eotf(vec3 pq) {
    const float pq_m1 = 0.1593017578125;
    const float pq_m2 = 78.84375;
    const float pq_c1 = 0.8359375;
    const float pq_c2 = 18.8515625;
    const float pq_c3 = 18.6875;
    vec3 p = pow(max(pq, 0.0), vec3(1.0 / pq_m2));
    vec3 n = max(p - vec3(pq_c1), vec3(0.0));
    vec3 d = max(vec3(pq_c2) - pq_c3 * p, vec3(0.000001));
    return pow(n / d, vec3(1.0 / pq_m1));
}

float niri_luminance(vec3 rgb) {
    return dot(rgb, vec3(0.2627, 0.6780, 0.0593));
}

// Intersect the line to D65 gray with the target RGB cube. Both spaces share
// the gray axis, so the same chroma scale applies to the BT.2020 signal.
vec3 niri_limit_gamut(vec3 rgb, vec3 target, float gray) {
    float lo = min(target.r, min(target.g, target.b));
    float hi = max(target.r, max(target.g, target.b));
    if (lo >= 0.0 && hi <= niri_tm_out_scale)
        return rgb;

    if (gray <= 0.0 || gray >= niri_tm_out_scale)
        return vec3(max(gray, 0.0));
    float s = 1.0;
    if (hi > niri_tm_out_scale)
        s = (niri_tm_out_scale - gray) / (hi - gray);
    if (lo < 0.0) {
        float lower = gray / (gray - lo);
        // Equivalent to mixing with gray, but gives an exact zero on the
        // BT.2020 cube face where PQ would amplify cancellation error.
        if (lower <= s)
            return (rgb - lo) * lower;
    }
    return mix(vec3(gray), rgb, s);
}

// Modified Reinhard on ICtCp intensity, in linear BT.2020 (1.0 = 10,000 cd/m²).
vec3 niri_tonemap_apply(vec3 lin) {
    if (niri_tonemap < 0.5)
        return lin;

    // BT.2020 -> LMS and back (BT.2100 ICtCp definition, column-major).
    const mat3 to_lms = mat3(
        0.412109375,    0.166748046875, 0.024169921875,
        0.52392578125,  0.720458984375, 0.075439453125,
        0.06396484375,  0.11279296875,  0.900390625);
    const mat3 from_lms = mat3(
        3.436606694333, -0.791329555599, -0.025949899691,
       -2.506452118656,  1.983600451792, -0.098913714712,
        0.069845424323, -0.192270896193,  1.124863614402);

    vec3 lms = niri_pq_encode_extended(to_lms * lin);
    float intensity = 0.5 * (lms.x + lms.y);
    float relative = niri_pq_eotf(vec3(intensity)).x / niri_tm_ref_scale;
    relative *= (1.0 + relative * niri_tm_v) / (1.0 + relative);
    float mapped_linear = relative * niri_tm_ref_scale;
    float mapped = niri_pq_encode_extended(vec3(mapped_linear)).x;
    // The I column of the inverse ICtCp matrix is (1, 1, 1). Adding the same
    // delta to L'M'S' changes only intensity and preserves both chroma axes.
    lin = from_lms * niri_pq_eotf(lms + (mapped - intensity));

    // Desaturate at constant Y. For bright greens Y can exceed the peak even
    // while I still has detail. Reserve half of I's remaining headroom on the
    // gray axis so those highlights approach white gradually.
    float gray = min(niri_luminance(lin), 0.5 * (mapped_linear + niri_tm_out_scale));
    lin = niri_limit_gamut(lin, lin, gray);
    // Guard against roundoff at the cube faces and input above its declared peak.
    return clamp(lin, 0.0, niri_tm_out_scale);
}

// BT.2100 inverse HLG OETF, returning scene-linear light in the source gamut.
vec3 niri_hlg_scene(vec3 signal) {
    const float a = 0.17883277;
    const float b = 0.28466892;
    const float c = 0.55991073;
    vec3 low = signal * signal / 3.0;
    vec3 high = (exp((signal - c) / a) + b) / 12.0;
    return mix(low, high, step(vec3(0.5), signal));
}

vec3 niri_hdr_linear(vec3 rgb) {
    rgb = clamp(rgb, 0.0, 1.0);
    vec3 lin = niri_hlg_scale > 0.0 ? niri_hlg_scene(rgb) : niri_pq_eotf(rgb);
    if (niri_use_gamut > 0.5)
        lin = niri_gamut * lin;
    if (niri_hlg_scale > 0.0) {
        // BT.2100 reference OOTF. A single scene luminance gain preserves hue.
        // Gamma 1.2 gives 203 cd/m² at 75% on the 1000 cd/m² reference display.
        float y = niri_luminance(lin);
        lin *= niri_hlg_scale * pow(max(y, 0.0), 0.2);
    }
    float gain = niri_hdr_ref_scale > 0.0 ? niri_hdr_ref_scale : 1.0;
    return niri_tonemap_apply(lin * gain);
}

vec4 niri_to_sdr(vec4 color) {
    float a = color.a;
    vec3 rgb = niri_hdr_linear(a > 0.0 ? color.rgb / a : color.rgb);
    const mat3 to_bt709 = mat3(
        1.660491, -0.124550, -0.018151,
       -0.587641,  1.132900, -0.100579,
       -0.072850, -0.008349,  1.118730);
    float ref_scale = niri_ref_lum_scale > 0.0 ? niri_ref_lum_scale : 0.0203;
    rgb = clamp((to_bt709 * rgb) / ref_scale, 0.0, 1.0);
    return vec4(pow(rgb, vec3(1.0 / 2.2)) * a, a);
}

// Keep FP16 values near unity at desktop white. PQ math uses 1.0 = 10,000 nits.
vec3 niri_to_hdr(vec3 lin) {
    return niri_linear_target > 0.5 ? lin * 100.0 : niri_pq_inv_eotf(lin);
}

float niri_bayer2(vec2 p) {
    vec2 bit = mod(p, 2.0);
    return 2.0 * abs(bit.x - bit.y) + bit.y;
}

vec3 niri_dither_pq10(vec3 pq) {
    // One centered 8x8 Bayer threshold for all channels, fixed to the output pixel.
    vec2 p = floor(gl_FragCoord.xy);
    float rank = 16.0 * niri_bayer2(p) + 4.0 * niri_bayer2(floor(p * 0.5))
               + niri_bayer2(floor(p * 0.25));
    // PQ10 decoded through FP16 can miss the original code by ~0.11 LSB
    // with truncation. Protect those codes without rescaling the other thresholds.
    float threshold = clamp((rank + 0.5) / 64.0, 0.125, 0.875);
    return floor(clamp(pq, 0.0, 1.0) * 1023.0 + threshold) / 1023.0;
}

// Premultiplied in, premultiplied out.
vec4 niri_blend(vec4 color) {
    // The composed primary plane is opaque over black. Its RGB already includes coverage.
    if (niri_encode_pq > 0.5) {
        vec3 lin = color.rgb * 0.01;
        // Preserve scene Y here even when gray exceeds the display peak.
        if (niri_use_gamut > 0.5)
            lin = niri_limit_gamut(lin, niri_gamut * lin, niri_luminance(lin));
        vec3 pq = niri_pq_inv_eotf(lin);
        if (niri_encode_pq > 1.5)
            pq = niri_dither_pq10(pq);
        return vec4(pq, 1.0);
    }
    if (niri_hdr_to_sdr > 0.5)
        return niri_to_sdr(color);

    if (niri_pq_gamut > 0.5 || niri_hlg_scale > 0.0) {
        float a = color.a;
        vec3 rgb = a > 0.0 ? color.rgb / a : color.rgb;
        return vec4(niri_to_hdr(niri_hdr_linear(rgb)) * a, a);
    }

    if (niri_hdr_pq < 0.5 && niri_linear < 0.5) {
        // BT.2020-container PQ content within the output peak otherwise passes through
        // numerically. When its reference white differs from the output's, rescale it in
        // linear light and re-encode. An unset parameter block passes through.
        if (niri_hdr_ref_scale > 0.0 && abs(niri_hdr_ref_scale - 1.0) > 0.00001) {
            float a = color.a;
            vec3 rgb = a > 0.0 ? color.rgb / a : color.rgb;
            rgb = niri_pq_inv_eotf(niri_pq_eotf(min(rgb, 1.0)) * niri_hdr_ref_scale);
            return vec4(rgb * a, a);
        }
        return color;
    }

    float a = color.a;
    vec3 rgb = a > 0.0 ? color.rgb / a : color.rgb;

    // BT.709 -> BT.2020 primaries, linear light, D65 (column-major).
    const mat3 to_bt2020 = mat3(
        0.627404, 0.069097, 0.016391,
        0.329283, 0.919540, 0.088013,
        0.043313, 0.011362, 0.895595);

    if (niri_linear > 0.5) {
        if (niri_hdr_pq > 0.5) {
            // Extended-linear content on an HDR output: absolute mapping to PQ, clamped to
            // the output volume, never tone mapped.
            rgb = niri_use_gamut > 0.5 ? niri_gamut * rgb : to_bt2020 * rgb;
            rgb = niri_to_hdr(rgb * niri_linear_scale);
        } else {
            // Extended-linear content on an SDR output: anchor the reference white to
            // display white, clamp the HDR headroom away, and gamma-encode.
            if (niri_use_gamut > 0.5)
                rgb = niri_gamut * rgb;
            rgb = pow(clamp(rgb * niri_linear_to_ref, 0.0, 1.0), vec3(1.0 / 2.2));
        }
        return vec4(rgb * a, a);
    }

    // Pure 2.2 power decode: matches how SDR displays actually respond to the signal.
    rgb = pow(max(rgb, vec3(0.0)), vec3(2.2));

    rgb = niri_use_gamut > 0.5 ? niri_gamut * rgb : to_bt2020 * rgb;

    rgb = niri_to_hdr(rgb * niri_ref_lum_scale);
    return vec4(rgb * a, a);
}

void main() {
    // Opaque formats are handled by an image view swizzle forcing alpha to one,
    // so a plain multiply matches both GLES texture shader variants.
    vec4 color = texture(tex, v_coords) * data.rect_size_misc.z;

    color = niri_blend(color);

    if (data.rect_size_misc.w == 1.0) {
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
    }

    out_color = color;
}
