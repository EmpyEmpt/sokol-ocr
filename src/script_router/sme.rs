//! Optional shared-weight FP32 classifier. The ordinary Rust implementation
//! remains available for other hardware and unsupported vector lengths.

use std::{ffi::c_void, sync::OnceLock};

unsafe extern "C" {
    fn sysctlbyname(
        name: *const i8,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> i32;
    fn sokol_router_sme(
        weights: *const f32,
        classes: i32,
        input: *const f32,
        output: *mut f32,
        batch: i32,
        compact: bool,
    ) -> bool;
}

fn supported() -> bool {
    let mut available = 0i32;
    let mut bytes = size_of::<i32>();
    // SAFETY: the kernel writes at most the indicated size and does not
    // retain pointers to these locals. No accelerated code has run yet.
    let rc = unsafe {
        sysctlbyname(
            c"hw.optional.arm.FEAT_SME2".as_ptr(),
            (&mut available as *mut i32).cast(),
            &mut bytes,
            std::ptr::null_mut(),
            0,
        )
    };
    rc == 0 && bytes == size_of::<i32>() && available == 1
}

pub(super) fn route<const N: usize>(
    weights: &[f32],
    input: &[f32],
    output: &mut Vec<f32>,
    compact: bool,
) -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    const IMAGE: usize = 16 * 96;
    let batch = input.len() / IMAGE;
    let layers = match (compact, N) {
        (true, 8) => 29_080,
        (false, 2 | 8) => 52_168,
        _ => return false,
    };
    if weights.len() != layers + 65 * N
        || !(1..=64).contains(&batch)
        || input.len() != batch * IMAGE
        || !*ENABLED.get_or_init(supported)
    {
        return false;
    }
    output.resize(batch * 6 * 64, 0.);
    // SAFETY: each head has one fixed embedded parameter array. The native
    // reader copies its kernels once, uses a private workspace on each
    // call and writes at most six 64-channel features per 16 x 96 strip.
    unsafe {
        sokol_router_sme(
            weights.as_ptr(),
            N as i32,
            input.as_ptr(),
            output.as_mut_ptr(),
            batch as i32,
            compact,
        )
    }
}
