//! Multiply an M x K patch matrix by a transposed N x K weight matrix.
//! BLAS beta=1 adds the skip connection in the same pass as convolution.

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub(crate) fn matmul(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize, add: bool) {
    strided(a, b, c, k, n, k, add);
}

// A row of weights can be a horizontal slice of a larger OHWI kernel.
pub(super) fn strided(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    k: usize,
    n: usize,
    stride: usize,
    add: bool,
) {
    let m = a.len() / k;
    assert_eq!(a.len(), m * k);
    assert!(n > 0 && stride >= k && b.len() >= (n - 1) * stride + k);
    assert_eq!(c.len(), m * n);
    let beta = if add { 1.0 } else { 0.0 };

    // SAFETY: all three buffer lengths are checked above. Rust borrows
    // guarantee C cannot overlap A or B. Model dimensions fit in i32.
    #[cfg(target_os = "macos")]
    unsafe {
        const ROW_MAJOR: i32 = 101;
        const NO_TRANSPOSE: i32 = 111;
        const TRANSPOSE: i32 = 112;
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANSPOSE,
            TRANSPOSE,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            stride as i32,
            beta,
            c.as_mut_ptr(),
            n as i32,
        );
    }

    #[cfg(not(target_os = "macos"))]
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            1,
            stride as isize,
            beta,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}
