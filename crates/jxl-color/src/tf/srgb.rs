/// Converts the linear samples with the sRGB transfer curve.
pub fn linear_to_srgb(samples: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    let samples = {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { linear_to_srgb_aarch64_neon(samples) }
        } else {
            samples
        }
    };

    #[cfg(target_arch = "x86_64")]
    let samples = {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { linear_to_srgb_x86_64_avx2(samples) }
        } else {
            samples
        }
    };

    linear_to_srgb_generic(samples);
}

fn linear_to_srgb_generic(samples: &mut [f32]) {
    for x in samples {
        let a = x.abs();
        *x = if a <= 0.0031308 {
            12.92 * a
        } else {
            crate::fastmath::fast_powf_generic(a, 1.0 / 2.4) * 1.055 - 0.055
        }
        .copysign(*x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "fma")]
unsafe fn linear_to_srgb_x86_64_avx2(samples: &mut [f32]) -> &mut [f32] {
    use std::arch::x86_64::*;

    let sign_mask = _mm256_set1_ps(-0.0);
    let (chunks, remainder) = samples.as_chunks_mut::<8>();
    for chunk in chunks {
        let v = _mm256_loadu_ps(chunk.as_ptr());
        let sign = _mm256_and_ps(sign_mask, v);
        let v = _mm256_andnot_ps(sign_mask, v);

        let mask = _mm256_cmp_ps(v, _mm256_set1_ps(0.0031308), _CMP_LE_OS);
        let lin = _mm256_mul_ps(v, _mm256_set1_ps(12.92));
        let exp = crate::fastmath::fast_powf_x86_64_avx2(v, _mm256_set1_ps(1.0 / 2.4));
        let exp = _mm256_fmadd_ps(exp, _mm256_set1_ps(1.055), _mm256_set1_ps(-0.055));
        let v = _mm256_blendv_ps(exp, lin, mask);
        _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_or_ps(v, sign));
    }
    remainder
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn linear_to_srgb_aarch64_neon(samples: &mut [f32]) -> &mut [f32] {
    use std::arch::aarch64::*;

    let sign_mask = vdupq_n_u32(0x8000_0000);
    let (chunks, remainder) = samples.as_chunks_mut::<4>();
    for chunk in chunks {
        let signed = vld1q_f32(chunk.as_ptr());
        let v = vabsq_f32(signed);

        let mask = vcleq_f32(v, vdupq_n_f32(0.0031308));
        let lin = vmulq_n_f32(v, 12.92);
        let exp = crate::fastmath::fast_powf_aarch64_neon(v, 1.0 / 2.4);
        let exp = vfmaq_n_f32(vdupq_n_f32(-0.055), exp, 1.055);
        let v = vbslq_f32(mask, lin, exp);
        vst1q_f32(chunk.as_mut_ptr(), vbslq_f32(sign_mask, signed, v));
    }
    remainder
}

/// Converts samples in sRGB transfer curve to linear. Inverse of `linear_to_srgb`.
pub fn srgb_to_linear(samples: &mut [f32]) {
    #[allow(clippy::excessive_precision)]
    const P: [f32; 5] = [
        2.200248328e-4,
        1.043637593e-2,
        1.624820318e-1,
        7.961564959e-1,
        8.210152774e-1,
    ];
    #[allow(clippy::excessive_precision)]
    const Q: [f32; 5] = [
        2.631846970e-1,
        1.076976492,
        4.987528350e-1,
        -5.512498495e-2,
        6.521209011e-3,
    ];

    for x in samples {
        let a = x.abs();
        *x = if a <= 0.04045 {
            a / 12.92
        } else {
            crate::fastmath::rational_poly::eval_generic(a, P, Q)
        }
        .copysign(*x);
    }
}

#[cfg(test)]
mod tests {
    fn check(convert: fn(&mut [f32])) {
        // Past 1.0 too, where the samples of an HDR image are.
        let input = (0..=100_003)
            .map(|idx| idx as f32 * 1e-5)
            .chain((1..=1001).map(|idx| idx as f32 * 0.1));
        for linear in input.clone().zip(input.map(|x| -x)).map(|(x, y)| [x, y]) {
            // Long enough for the vectorised part.
            let mut samples = [linear; 5].concat();
            convert(&mut samples);
            for (sample, linear) in samples.iter().zip([linear; 5].concat()) {
                let a = f64::from(linear.abs());
                let expected = if a <= 0.0031308 {
                    12.92 * a
                } else {
                    1.055 * a.powf(1.0 / 2.4) - 0.055
                }
                .copysign(f64::from(linear));
                let diff = (expected - f64::from(*sample)).abs();
                assert!(
                    diff <= 2e-6 * expected.abs().max(1.0),
                    "{linear}: {sample} is not {expected}"
                );
            }
        }
    }

    #[test]
    fn linear_to_srgb_is_exact() {
        check(super::linear_to_srgb);
    }

    #[test]
    fn linear_to_srgb_generic_is_exact() {
        check(super::linear_to_srgb_generic);
    }
}
