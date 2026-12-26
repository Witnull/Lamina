// include/lamina/kernels/session_ref.cuh - what the rows of a shared pass read of their session: cells and states whose
// copies, one a session, lie `stride` values apart, the rows' session in a device word, so that one captured graph
// serves every session.  A kernel that takes a pointer or a SessionRef reads here() of it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {

template <class T> struct SessionRef {
    T* first;            // session 0's
    const int32_t* of;   // the rows' session (device)
    size_t stride;
};
/// What session `s` has at `p`, by the session *of: `p` lies `s` strides past session 0's
template <class T> SessionRef<T> session_ref(T* p, size_t stride, int s, const int32_t* of) {
    return {p - (size_t) s * stride, of, stride};
}

template <class T> __device__ __forceinline__ T* here(T* p) { return p; }
template <class T> __device__ __forceinline__ T* here(const SessionRef<T>& r) { return r.first + *r.of * r.stride; }

}   // namespace lamina::kernels
