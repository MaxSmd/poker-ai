//! Ask the kernel to back a large array with huge pages.
//!
//! The regret table and the blueprint are tens of gigabytes read at random:
//! with 4 KB pages nearly every access also misses the TLB and pays for a page
//! walk; with 2 MB pages the translations mostly fit in cache.  Many Linux
//! distributions grant huge pages only on request (`madvise` in
//! `/sys/kernel/mm/transparent_hugepage/enabled`), so request them.
//!
//! Purely advice: it never changes contents, and a kernel that refuses leaves
//! things as they were.  It works best before the array is first touched;
//! memory already in use is only converted in the background.

/// Advise huge pages for `data`.  A no-op off Linux.
#[cfg(target_os = "linux")]
pub fn advise_huge_pages<T>(data: &mut [T]) {
    // Safety: no arguments, no memory touched.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let Ok(page) = usize::try_from(page) else { return };
    let start = data.as_mut_ptr() as usize;
    let end = start + std::mem::size_of_val(data);
    // Whole pages inside the array only: the address must be page-aligned,
    // and the pages at either end may hold someone else's data.
    let (first, last) = (start.next_multiple_of(page), end - end % page);
    if first >= last {
        return;
    }
    // Safety: `first..last` lies within `data`, which is exclusively borrowed,
    // and MADV_HUGEPAGE does not alter its contents.
    unsafe {
        libc::madvise(first as *mut libc::c_void, last - first, libc::MADV_HUGEPAGE);
    }
}

/// Advise huge pages for `data`.  A no-op off Linux.
#[cfg(not(target_os = "linux"))]
pub fn advise_huge_pages<T>(_data: &mut [T]) {}

#[cfg(test)]
mod tests {
    use super::advise_huge_pages;

    /// Any length and alignment is accepted, and the contents survive.
    #[test]
    fn advice_leaves_the_contents_alone() {
        for len in [0usize, 1, 5_000, 3 << 20] {
            let mut v: Vec<u16> = (0..len).map(|i| i as u16).collect();
            advise_huge_pages(&mut v);
            if len > 1 {
                advise_huge_pages(&mut v[1..]);
            }
            assert!(v.iter().enumerate().all(|(i, &x)| x == i as u16));
        }
    }
}
