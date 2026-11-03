#include <mim/axm.h>
#include <mim/def.h>
#include <mim/world.h>

#include "mim/plug/device/device.h"

namespace mim::plug::device {

namespace {

/// `Member T ts`: walk the type list; an open `T` stays stuck.
const Def* member_ty(World& w, const Def* T, const Def* ts) {
    while (auto inj = ts->isa<Inj>()) {
        if (inj->index() == 0) return T->is_closed() ? w.type_bot() : nullptr; // nil
        auto payload = inj->value();
        auto head    = payload->proj(2, 0);
        if (head == T) return w.sigma();
        if (!T->is_closed() || !head->is_closed()) return nullptr;
        ts = payload->proj(2, 1);
    }
    return nullptr;
}

} // namespace

const Def* normalize_member_ty(const Def* type, const Def*, const Def* arg) {
    auto& w      = type->world();
    auto [T, ts] = arg->projs<2>();
    return member_ty(w, T, ts);
}

const Def* normalize_mk_member(const Def* type, const Def*, const Def* arg) {
    auto& w      = type->world();
    auto [T, ts] = arg->projs<2>();
    auto ty      = member_ty(w, T, ts);
    if (!ty) return {};
    if (ty == w.type_bot()) T->blame("type is not in the supported list").bail();
    return w.tuple();
}

MIM_device_NORMALIZER_IMPL

} // namespace mim::plug::device
