#pragma once

#include <tuple>
#include <utility>

#include <drjit/array.h>
#include <drjit/array_traverse.h>
#include <drjit-core/jit.h>

NAMESPACE_BEGIN(mitsuba)

/**
 * Copy ``src`` into ``dst`` without replacing evaluated DrJit indices.
 *
 * A pose update has to change the camera and instance matrices, and the OptiX
 * handle has to change, while a frozen render keeps reading the same variable
 * indices. When ``dst`` is already an evaluated array of the same type and
 * width, the bytes are copied into that allocation. Otherwise ``dst`` takes
 * ``src`` and is made opaque so the next update can be done in place.
 */
template <typename T>
void keep_index(T &dst, const T &src);

namespace detail {

template <typename Dst, typename Src, size_t... Is>
void keep_index_tuple(Dst &&dst, Src &&src, std::index_sequence<Is...>) {
    (keep_index(drjit::get<Is>(dst), drjit::get<Is>(src)), ...);
}

template <typename T>
void keep_index_leaf(T &dst, const T &src) {
    if (!src.index()) {
        dst = src;
        return;
    }
    dr::eval(src);
    uint32_t src_index = src.index();
    bool compatible = dst.index() &&
                      jit_var_size(dst.index()) == jit_var_size(src_index) &&
                      jit_var_type(dst.index()) == jit_var_type(src_index) &&
                      jit_var_state(dst.index()) == VarState::Evaluated;
    if (!compatible) {
        dst = src;
        dr::make_opaque(dst);
        return;
    }

    void *dst_ptr = nullptr;
    uint32_t dst_ref = jit_var_data(dst.index(), &dst_ptr);
    void *src_ptr = nullptr;
    uint32_t src_ref = jit_var_data(src_index, &src_ptr);
    VarInfo info = jit_var_info(dst_ref);
    jit_memcpy(info.backend, dst_ptr, src_ptr,
               info.size * jit_type_size(info.type));
    jit_var_dec_ref(dst_ref);
    jit_var_dec_ref(src_ref);
}

} // namespace detail

/**
 * Point ``field`` back at a stable transform after a parameter write.
 *
 * ``SceneParameters`` replaces the traversed transform before
 * ``parameters_changed`` runs. A frozen kernel still reads the previous
 * indices, so the new matrix is copied into ``stable`` and the field is
 * pointed back at that allocation.
 */
template <typename Field, typename Transform>
void restore_stable_transform(Field &field, Transform &stable, bool &ready) {
    Transform incoming = field.value();
    incoming.update();
    if (!ready) {
        stable = incoming;
        dr::make_opaque(stable);
        ready = true;
    } else {
        keep_index(stable, incoming);
    }
    field.value() = stable;
    field.refresh_scalar();
}

template <typename T>
void keep_index(T &dst, const T &src) {
    if constexpr (dr::is_jit_v<T> && dr::depth_v<T> == 1) {
        detail::keep_index_leaf(dst, src);
    } else if constexpr (dr::is_traversable_v<T>) {
        auto dst_fields = dr::fields(dst);
        auto src_fields = dr::fields(src);
        constexpr size_t count =
            std::tuple_size_v<std::decay_t<decltype(dst_fields)>>;
        detail::keep_index_tuple(dst_fields, src_fields,
                                 std::make_index_sequence<count>{});
    } else {
        dst = src;
    }
}

NAMESPACE_END(mitsuba)
