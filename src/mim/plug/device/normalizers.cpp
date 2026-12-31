#include <optional>
#include <utility>

#include <mim/axm.h>
#include <mim/def.h>
#include <mim/lam.h>
#include <mim/tuple.h>
#include <mim/union.h>
#include <mim/world.h>

#include "mim/plug/device/device.h"
#include "mim/plug/layout/layout.h"
#include "mim/plug/math/math.h"

namespace mim::plug::device {

namespace {

enum class Tri { False, True, Unknown };

Tri tri_and(Tri a, Tri b) {
    if (a == Tri::False || b == Tri::False) return Tri::False;
    if (a == Tri::True && b == Tri::True) return Tri::True;
    return Tri::Unknown;
}

const Def* tri_to_ty(World& w, Tri t) {
    switch (t) {
    case Tri::True: return w.sigma();
    case Tri::False: return w.type_bot();
    case Tri::Unknown: return nullptr;
    }
    return nullptr;
}

const Def* tri_to_pf(World& w, Tri t, const Def* blame, const char* msg) {
    if (t == Tri::Unknown) return {};
    if (t == Tri::False) blame->blame("{}", msg).bail();
    return w.tuple();
}

/// Evaluates a proof-type (`[]`, `⊥`, or a `Sigma` of proof-types) to `Tri`.
Tri tri_of_prop(World& w, const Def* ty) {
    if (!ty) return Tri::Unknown;
    if (ty == w.type_bot()) return Tri::False;
    if (ty == w.sigma()) return Tri::True;
    if (auto sig = ty->isa<Sigma>()) {
        Tri acc = Tri::True;
        for (auto op : sig->ops()) {
            acc = tri_and(acc, tri_of_prop(w, op));
            if (acc == Tri::False) return Tri::False;
        }
        return acc;
    }
    if (auto arr = ty->isa<Arr>()) {
        if (auto n = Lit::isa<u64>(arr->op(0)); n && *n == 0) return Tri::True;
        return tri_of_prop(w, arr->body());
    }
    return Tri::Unknown;
}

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

/// Returns the variant tag `0..16` of a concrete `DType` value.
std::optional<u64> dtype_tag_opt(const Def* dt) {
    auto inj = dt->isa<Inj>();
    if (!inj) return {};
    return inj->index();
}

/// Byte width for each `DType` tag (`0..16`).
std::optional<u64> dtype_bytes_opt(u64 tag) {
    static constexpr u64 kBytes[17] = {
        1, // bool_
        1, // i8
        2, // i16
        4, // i32
        8, // i64
        1, // u8
        2, // u16
        4, // u32
        8, // u64
        1, // fp8_e4m3
        1, // fp8_e5m2
        2, // f16
        2, // bf16
        4, // tf32
        4, // f32
        8, // f64
        8, // nat_
    };
    if (tag >= 17) return {};
    return kBytes[tag];
}

const Def* dtype_ty_of(World& w, u64 tag) {
    switch (tag) {
    case 0: return w.type_bool();          // bool_
    case 1: return w.type_i8();            // i8
    case 2: return w.type_i16();           // i16
    case 3: return w.type_i32();           // i32
    case 4: return w.type_i64();           // i64
    case 5: return w.type_i8();            // u8
    case 6: return w.type_i16();           // u16
    case 7: return w.type_i32();           // u32
    case 8: return w.type_i64();           // u64
    case 9: return math::type_f(w, 3, 4);  // fp8_e4m3
    case 10: return math::type_f(w, 2, 5); // fp8_e5m2
    case 11: return math::type_f(w, 10, 5); // f16
    case 12: return math::type_f(w, 7, 8);  // bf16
    case 13: return math::type_f(w, 10, 8); // tf32
    case 14: return math::type_f(w, 23, 8); // f32
    case 15: return math::type_f(w, 52, 11); // f64
    case 16: return w.type_nat();           // nat_
    default: return nullptr;
    }
}

Tri check_dtype_mask(const Def* dt, const Def* mask) {
    auto tag = dtype_tag_opt(dt);
    auto m   = Lit::isa<u64>(mask);
    if (!tag || !m) return Tri::Unknown;
    if (*tag >= 17) return Tri::False;
    return ((*m >> *tag) & 1ULL) != 0ULL ? Tri::True : Tri::False;
}

Tri check_op_dtype_mask(const Def* n, const Def* op, const Def* dt, const Def* tbl) {
    auto ln  = Lit::isa<u64>(n);
    auto lop = Lit::isa<u64>(op);
    if (!ln || !lop) return Tri::Unknown;
    if (*lop >= *ln) return Tri::False;
    const Def* mask = (*ln == 1) ? tbl : tbl->proj(*ln, *lop);
    return check_dtype_mask(dt, mask);
}

Tri check_dtype_pair_mem(const Def* dt_in, const Def* dt_out, const Def* list) {
    auto t_in  = dtype_tag_opt(dt_in);
    auto t_out = dtype_tag_opt(dt_out);
    bool saw_unknown = !t_in || !t_out;

    while (auto inj = list->isa<Inj>()) {
        if (inj->index() == 0) return saw_unknown ? Tri::Unknown : Tri::False;
        auto payload = inj->value();
        auto head    = payload->proj(2, 0);
        auto h_in    = dtype_tag_opt(head->proj(2, 0));
        auto h_out   = dtype_tag_opt(head->proj(2, 1));
        if (t_in && t_out && h_in && h_out) {
            if (*t_in == *h_in && *t_out == *h_out) return Tri::True;
        } else {
            saw_unknown = true;
        }
        list = payload->proj(2, 1);
    }
    return Tri::Unknown;
}

Tri check_cast_rule_mem(const Def* rule, const Def* list) {
    auto r_src  = dtype_tag_opt(rule->proj(3, 0));
    auto r_dst  = dtype_tag_opt(rule->proj(3, 1));
    auto r_mode = rule->proj(3, 2)->isa<Inj>();
    bool saw_unknown = !r_src || !r_dst || !r_mode;

    while (auto inj = list->isa<Inj>()) {
        if (inj->index() == 0) return saw_unknown ? Tri::Unknown : Tri::False;
        auto payload = inj->value();
        auto head    = payload->proj(2, 0);
        auto h_src   = dtype_tag_opt(head->proj(3, 0));
        auto h_dst   = dtype_tag_opt(head->proj(3, 1));
        auto h_mode  = head->proj(3, 2)->isa<Inj>();
        if (r_src && r_dst && r_mode && h_src && h_dst && h_mode) {
            if (*r_src == *h_src && *r_dst == *h_dst && r_mode->index() == h_mode->index()) return Tri::True;
        } else {
            saw_unknown = true;
        }
        list = payload->proj(2, 1);
    }
    return Tri::Unknown;
}

Tri check_mma_dtype_mem(const Def* quad, const Def* list) {
    auto q_a = dtype_tag_opt(quad->proj(4, 0));
    auto q_b = dtype_tag_opt(quad->proj(4, 1));
    auto q_c = dtype_tag_opt(quad->proj(4, 2));
    auto q_d = dtype_tag_opt(quad->proj(4, 3));
    bool saw_unknown = !q_a || !q_b || !q_c || !q_d;

    while (auto inj = list->isa<Inj>()) {
        if (inj->index() == 0) return saw_unknown ? Tri::Unknown : Tri::False;
        auto payload = inj->value();
        auto head    = payload->proj(2, 0);
        auto h_a     = dtype_tag_opt(head->proj(4, 0));
        auto h_b     = dtype_tag_opt(head->proj(4, 1));
        auto h_c     = dtype_tag_opt(head->proj(4, 2));
        auto h_d     = dtype_tag_opt(head->proj(4, 3));
        if (q_a && q_b && q_c && q_d && h_a && h_b && h_c && h_d) {
            if (*q_a == *h_a && *q_b == *h_b && *q_c == *h_c && *q_d == *h_d) return Tri::True;
        } else {
            saw_unknown = true;
        }
        list = payload->proj(2, 1);
    }
    return Tri::Unknown;
}

/// Unwraps `option.Opt T` (`[] ∪ T`):
///   - `std::nullopt`: stuck (not an `Inj`)
///   - `nullptr`:      `option.none` (payload has unit type `[]`)
///   - non-null:       `option.some v`
std::optional<const Def*> opt_unwrap(World& w, const Def* opt) {
    auto inj = opt->isa<Inj>();
    if (!inj) return {};
    auto val = inj->value();
    if (val->type() == w.sigma()) return static_cast<const Def*>(nullptr);
    return val;
}

Tri check_swizzle_ok(const Def* mask, const Def* dt, const Def* sw) {
    auto m_mask = Lit::isa<u64>(mask);
    auto tag    = dtype_tag_opt(dt);
    auto b_val  = Lit::isa<u64>(sw->proj(3, 0));
    auto m_val  = Lit::isa<u64>(sw->proj(3, 1));
    auto s_val  = Lit::isa<u64>(sw->proj(3, 2));
    if (!m_mask || !tag || !b_val || !m_val || !s_val) return Tri::Unknown;

    auto bytes = dtype_bytes_opt(*tag);
    if (!bytes) return Tri::False;

    if (*b_val == 0) {
        return (*m_val == 0 && *s_val == 0 && ((*m_mask & 1ULL) != 0ULL)) ? Tri::True : Tri::False;
    }
    if (*b_val >= 1 && *b_val <= 3) {
        if ((*m_mask & (1ULL << *b_val)) == 0ULL) return Tri::False;
        if (*s_val != 3 || *m_val >= 64) return Tri::False;
        return ((1ULL << *m_val) * *bytes == 16ULL) ? Tri::True : Tri::False;
    }
    return Tri::False;
}

/// Applies `f` to `arg` and beta-reduces any outer `Lam` applications (e.g. `TileReq` closures).
const Def* eval_app(World& w, const Def* f, const Def* arg) {
    const Def* cur = w.app(f, arg);
    for (int i = 0; i < 16; ++i) {
        if (auto app = cur->isa<App>()) {
            if (auto lam = app->callee()->isa<Lam>()) {
                if (lam->body()) {
                    cur = lam->reduce_body(app->arg());
                    continue;
                }
            }
        }
        break;
    }
    return cur;
}

const Def* layout_mode_at(World& w, const Def* l, u64 idx) {
    return w.app(w.annex<layout::mode_at>(), w.tuple({l, w.lit_nat(idx)}));
}

const Def* layout_pair(World& w, const Def* a, const Def* b) {
    auto it_ty = a->proj(3, 0)->type();
    auto sh    = w.inj(it_ty, 1, w.tuple({w.lit_nat(2), w.tuple({a->proj(3, 0), b->proj(3, 0)})}));
    auto st    = w.inj(it_ty, 1, w.tuple({w.lit_nat(2), w.tuple({a->proj(3, 1), b->proj(3, 1)})}));
    auto pf    = w.tuple({a->proj(3, 2), b->proj(3, 2)});
    return w.tuple({sh, st, pf});
}

const Def* layout_size_of(World& w, const Def* l) {
    return w.app(w.annex<layout::size>(), l->proj(3, 0));
}

std::pair<Tri, const Def*> checked_logical_divide(World& w, const Def* a, const Def* t) {
    auto sz_a    = layout_size_of(w, a);
    auto comp_ty = w.app(w.annex<layout::Complementable>(), w.tuple({t, sz_a}));
    auto c_tri   = tri_of_prop(w, comp_ty);
    if (c_tri != Tri::True) return {c_tri, nullptr};

    auto comp_pf = w.app(w.annex<layout::mk_complementable>(), w.tuple({t, sz_a}));
    auto comp    = w.app(w.annex<layout::complement_checked>(), w.tuple({t, sz_a, comp_pf}));
    auto paired  = layout_pair(w, t, comp);
    auto cmp_ty  = w.app(w.app(w.annex<layout::Composable>(), a), paired);
    auto cmp_tri = tri_of_prop(w, cmp_ty);
    if (cmp_tri != Tri::True) return {cmp_tri, nullptr};

    auto cmp_pf = w.app(w.app(w.annex<layout::mk_composable>(), a), paired);
    auto res    = w.app(w.app(w.app(w.annex<layout::compose_checked>(), a), paired), cmp_pf);
    return {Tri::True, res};
}

const Def* unwrap_singleton_mode(World& w, const Def* m) {
    auto sh = m->proj(3, 0);
    auto st = m->proj(3, 1);
    auto pf = m->proj(3, 2);
    while (auto ish = sh->isa<Inj>()) {
        if (ish->index() != 1) break;
        auto n = Lit::isa<u64>(ish->value()->proj(2, 0));
        if (!n || *n != 1) break;
        auto ist = st->isa<Inj>();
        if (!ist || ist->index() != 1) break;
        sh = ish->value()->proj(2, 1);
        st = ist->value()->proj(2, 1);
        pf = pf->proj(1, 0);
    }
    return w.tuple({sh, st, pf});
}

/// Flattens each top-level mode of `l` (rank 1 or 2) with `coalesce` when `size` is available.
const Def* try_coalesce_modes(World& w, const Def* l, u64 rank) {
    auto it_ty = l->proj(3, 0)->type();
    auto leaf  = [&](const Def* n) { return w.inj(it_ty, 0, n); };
    if (rank == 1) {
        auto sz         = w.app(w.annex<layout::size>(), l->proj(3, 0));
        auto flat_shape = leaf(sz);
        auto dom_ty     = w.app(w.annex<layout::DomainCompatible>(), w.tuple({l->proj(3, 0), flat_shape}));
        if (tri_of_prop(w, dom_ty) != Tri::True) return l;
        auto dom_pf = w.app(w.annex<layout::mk_domain_compatible>(), w.tuple({l->proj(3, 0), flat_shape}));
        return unwrap_singleton_mode(w, w.app(w.annex<layout::coalesce_checked>(), w.tuple({l, flat_shape, dom_pf})));
    }
    if (rank == 2) {
        auto m0 = try_coalesce_modes(w, layout_mode_at(w, l, 0), 1);
        auto m1 = try_coalesce_modes(w, layout_mode_at(w, l, 1), 1);
        return layout_pair(w, m0, m1);
    }
    return l;
}

std::pair<Tri, const char*> check_mem_layout_satisfies(World& w, const Def* req, const Def* dt, const Def* ml) {
    auto req_tile_opt  = req->proj(5, 0);
    auto req_dense     = req->proj(5, 1);
    auto req_align     = req->proj(5, 2);
    auto req_sw_mask   = req->proj(5, 3);
    auto req_allow_brc = req->proj(5, 4);

    auto ml_layout = ml->proj(3, 0);
    auto ml_sw     = ml->proj(3, 1);
    auto ml_off    = ml->proj(3, 2);

    Tri acc = Tri::True;

    // 1. Swizzle legality against `swizzle_mask` and `dtype_bytes dt`.
    Tri sw_tri = check_swizzle_ok(req_sw_mask, dt, ml_sw);
    if (sw_tri == Tri::False) return {Tri::False, "swizzle does not satisfy requirement"};
    acc = tri_and(acc, sw_tri);

    // 2. Broadcast check when `allow_brc == ff`.
    if (auto brc_lit = Lit::isa<bool>(req_allow_brc)) {
        if (!*brc_lit) {
            auto nb_ty  = w.app(w.annex<layout::NoBroadcast>(), ml_layout);
            auto nb_tri = tri_of_prop(w, nb_ty);
            if (nb_tri == Tri::False) return {Tri::False, "layout contains stride-0 broadcast"};
            acc = tri_and(acc, nb_tri);
        }
    } else {
        acc = tri_and(acc, Tri::Unknown);
    }

    // 3. Dense slab check when `require_dense == tt`.
    if (auto dense_lit = Lit::isa<bool>(req_dense)) {
        if (*dense_lit) {
            auto sz_l    = layout_size_of(w, ml_layout);
            auto comp_ty = w.app(w.annex<layout::Complementable>(), w.tuple({ml_layout, sz_l}));
            auto c_tri   = tri_of_prop(w, comp_ty);
            if (c_tri == Tri::False) return {Tri::False, "layout is not dense"};
            if (c_tri == Tri::True) {
                auto comp_pf = w.app(w.annex<layout::mk_complementable>(), w.tuple({ml_layout, sz_l}));
                auto comp    = w.app(w.annex<layout::complement_checked>(), w.tuple({ml_layout, sz_l, comp_pf}));
                auto comp_sz = layout_size_of(w, comp);
                auto eq_ty   = w.app(w.annex<layout::NatEq>(), w.tuple({comp_sz, w.lit_nat(1)}));
                auto eq_tri  = tri_of_prop(w, eq_ty);
                if (eq_tri == Tri::False) return {Tri::False, "layout is not dense"};
                acc = tri_and(acc, eq_tri);
            } else {
                acc = tri_and(acc, Tri::Unknown);
            }
        }
    } else {
        acc = tri_and(acc, Tri::Unknown);
    }

    // Element alignment: ceil(align_bytes / dtype_bytes dt) so align_bytes=1 works for all dtypes.
    const Def* elem_align = nullptr;
    auto align_val        = Lit::isa<u64>(req_align);
    auto tag              = dtype_tag_opt(dt);
    if (align_val && tag) {
        if (*align_val == 0) return {Tri::False, "alignment must be positive"};
        auto bytes = dtype_bytes_opt(*tag);
        if (!bytes) return {Tri::False, "invalid dtype"};
        elem_align = w.lit_nat((*align_val + *bytes - 1) / *bytes);
    } else {
        acc = tri_and(acc, Tri::Unknown);
    }

    // 4. Optional `TileReq` quotient check (pure CuTe `logical_divide` / `zipped_divide`).
    auto tr_opt = opt_unwrap(w, req_tile_opt);
    if (!tr_opt) return {Tri::Unknown, nullptr};

    if (*tr_opt == nullptr) {
        if (elem_align) {
            auto sa_ty  = w.app(w.annex<layout::StrideAligned>(), w.tuple({ml_layout, ml_off, elem_align}));
            auto sa_tri = tri_of_prop(w, sa_ty);
            if (sa_tri == Tri::False) return {Tri::False, "layout or offset is not aligned"};
            acc = tri_and(acc, sa_tri);
        }
        return {acc, nullptr};
    }

    auto tr         = *tr_opt;
    auto tr_tiler   = tr->proj(3, 0);
    auto tr_atom    = tr->proj(3, 1);
    auto tr_ord_opt = tr->proj(3, 2);

    auto tiler_l = eval_app(w, tr_tiler, dt);
    auto atom_l  = eval_app(w, tr_atom, dt);

    auto rank_ml = Lit::isa<u64>(w.app(w.annex<layout::rank>(), ml_layout->proj(3, 0)));
    auto rank_t  = Lit::isa<u64>(w.app(w.annex<layout::rank>(), tiler_l->proj(3, 0)));
    if (!rank_ml || !rank_t) return {Tri::Unknown, nullptr};

    const Def* inner = nullptr;
    const Def* outer = nullptr;
    if (*rank_ml == 1 && *rank_t == 1) {
        auto [d_tri, d] = checked_logical_divide(w, ml_layout, tiler_l);
        if (d_tri == Tri::False) return {Tri::False, "layout is not tile-dividable by TileReq tiler"};
        if (d_tri != Tri::True) return {Tri::Unknown, nullptr};
        inner = layout_mode_at(w, d, 0);
        outer = layout_mode_at(w, d, 1);
    } else if (*rank_ml == 2 && *rank_t == 1) {
        // `inner_mode_tiler`: split the innermost contiguous mode (mode 1) and check
        // outer alignment over `(mode 0, outer_1)`.
        auto [d1_tri, d1] = checked_logical_divide(w, layout_mode_at(w, ml_layout, 1), tiler_l);
        if (d1_tri == Tri::False) return {Tri::False, "layout inner mode is not tile-dividable by TileReq tiler"};
        if (d1_tri != Tri::True) return {Tri::Unknown, nullptr};
        inner = layout_mode_at(w, d1, 0);
        outer = layout_pair(w, layout_mode_at(w, ml_layout, 0), layout_mode_at(w, d1, 1));
    } else if (*rank_ml == 2 && *rank_t == 2) {
        auto [d0_tri, d0] = checked_logical_divide(w, layout_mode_at(w, ml_layout, 0), layout_mode_at(w, tiler_l, 0));
        if (d0_tri == Tri::False) return {Tri::False, "layout mode 0 is not tile-dividable by TileReq tiler"};
        if (d0_tri != Tri::True) return {Tri::Unknown, nullptr};
        auto [d1_tri, d1] = checked_logical_divide(w, layout_mode_at(w, ml_layout, 1), layout_mode_at(w, tiler_l, 1));
        if (d1_tri == Tri::False) return {Tri::False, "layout mode 1 is not tile-dividable by TileReq tiler"};
        if (d1_tri != Tri::True) return {Tri::Unknown, nullptr};
        inner = layout_pair(w, layout_mode_at(w, d0, 0), layout_mode_at(w, d1, 0));
        outer = layout_pair(w, layout_mode_at(w, d0, 1), layout_mode_at(w, d1, 1));
    } else {
        return {Tri::False, "layout rank does not match TileReq tiler rank"};
    }

    // Check `LayoutEq (coalesce inner, inner_atom dt)`.
    // Coalesce per mode first to drop trailing unit modes introduced by `logical_divide`
    // (e.g. `((8, 8), 1)` -> `(8, 8)`), falling back to `DomainCompatible(inner, atom_l)`
    // when the atom expects a coarser grouping.
    const Def* inner_to_cmp = try_coalesce_modes(w, inner, *rank_t);
    auto eq_ty              = w.app(w.app(w.annex<layout::LayoutEq>(), inner_to_cmp), atom_l);
    auto eq_tri             = tri_of_prop(w, eq_ty);
    if (eq_tri == Tri::True) {
        acc = tri_and(acc, Tri::True);
    } else {
        auto dom_ty  = w.app(w.annex<layout::DomainCompatible>(), w.tuple({inner->proj(3, 0), atom_l->proj(3, 0)}));
        auto dom_tri = tri_of_prop(w, dom_ty);
        if (dom_tri == Tri::False) {
            if (eq_tri == Tri::False) return {Tri::False, "inner tile layout does not match inner_atom"};
            return {Tri::False, "inner tile shape does not match inner_atom"};
        }
        if (dom_tri == Tri::True) {
            auto dom_pf     = w.app(w.annex<layout::mk_domain_compatible>(), w.tuple({inner->proj(3, 0), atom_l->proj(3, 0)}));
            auto inner_coal = w.app(w.annex<layout::coalesce_checked>(), w.tuple({inner, atom_l->proj(3, 0), dom_pf}));
            auto eq2_ty     = w.app(w.app(w.annex<layout::LayoutEq>(), inner_coal), atom_l);
            auto eq2_tri    = tri_of_prop(w, eq2_ty);
            if (eq2_tri == Tri::False) return {Tri::False, "inner tile layout does not match inner_atom"};
            acc = tri_and(acc, eq2_tri);
        } else {
            acc = tri_and(acc, Tri::Unknown);
        }
    }

    // Check optional `outer_order`.
    auto ord_opt = opt_unwrap(w, tr_ord_opt);
    if (!ord_opt) {
        acc = tri_and(acc, Tri::Unknown);
    } else if (*ord_opt != nullptr) {
        auto outer_coal = try_coalesce_modes(w, outer, *rank_ml);
        auto om_ty      = w.app(w.annex<layout::OrderMatches>(), w.tuple({outer_coal, *ord_opt}));
        auto om_tri     = tri_of_prop(w, om_ty);
        if (om_tri == Tri::False) return {Tri::False, "outer tile stride order does not match requirement"};
        acc = tri_and(acc, om_tri);
    }

    // Check outer quotient + base offset alignment.
    if (elem_align) {
        auto sa_ty  = w.app(w.annex<layout::StrideAligned>(), w.tuple({outer, ml_off, elem_align}));
        auto sa_tri = tri_of_prop(w, sa_ty);
        if (sa_tri == Tri::False) return {Tri::False, "outer layout or offset is not aligned"};
        acc = tri_and(acc, sa_tri);
    }

    return {acc, nullptr};
}

Tri check_no_gm_spill(const Def* policy, const Def* cost) {
    auto p_inj = policy->isa<Inj>();
    if (!p_inj) return Tri::Unknown;
    if (p_inj->index() == 1) return Tri::True; // allow_fallback

    auto needs_gm = cost->proj(2, 1);
    auto b        = Lit::isa<bool>(needs_gm);
    if (!b) return Tri::Unknown;
    return *b ? Tri::False : Tri::True;
}

std::pair<Tri, const char*> check_copy_rel_satisfies(World& w, const Def* rel, const Def* a, const Def* b) {
    auto inj = rel->isa<Inj>();
    if (!inj) return {Tri::Unknown, nullptr};
    if (inj->index() == 0) {
        auto ty = w.app(w.app(w.annex<layout::LayoutEq>(), a), b);
        return {tri_of_prop(w, ty), "source and destination layouts must match (CopyRel#same_layout)"};
    }
    if (inj->index() == 1) {
        auto ty = w.app(w.app(w.annex<layout::ModeSizeEq>(), a), b);
        return {tri_of_prop(w, ty), "source and destination mode sizes must match (CopyRel#mode_size_eq)"};
    }
    return {Tri::False, "invalid CopyRel"};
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

const Def* normalize_dtype_tag(const Def* type, const Def*, const Def* arg) {
    auto& w  = type->world();
    auto tag = dtype_tag_opt(arg);
    if (!tag) return {};
    return w.lit_nat(*tag);
}

const Def* normalize_dtype_bytes(const Def* type, const Def*, const Def* arg) {
    auto& w  = type->world();
    auto tag = dtype_tag_opt(arg);
    if (!tag) return {};
    auto bytes = dtype_bytes_opt(*tag);
    if (!bytes) return {};
    return w.lit_nat(*bytes);
}

const Def* normalize_dtype_ty(const Def* type, const Def*, const Def* arg) {
    auto& w  = type->world();
    auto tag = dtype_tag_opt(arg);
    if (!tag) return {};
    return dtype_ty_of(w, *tag);
}

const Def* normalize_dtype_mem_ty(const Def* type, const Def*, const Def* arg) {
    auto [dt, mask] = arg->projs<2>();
    return tri_to_ty(type->world(), check_dtype_mask(dt, mask));
}

const Def* normalize_mk_dtype_mem(const Def* type, const Def*, const Def* arg) {
    auto [dt, mask] = arg->projs<2>();
    return tri_to_pf(type->world(), check_dtype_mask(dt, mask), dt, "dtype is not supported by mask");
}

const Def* normalize_op_dtype_mem_ty(const Def* type, const Def* callee, const Def* arg) {
    auto n               = callee->as<App>()->arg();
    auto [op, dt, tbl]   = arg->projs<3>();
    return tri_to_ty(type->world(), check_op_dtype_mask(n, op, dt, tbl));
}

const Def* normalize_mk_op_dtype_mem(const Def* type, const Def* callee, const Def* arg) {
    auto n             = callee->as<App>()->arg();
    auto [op, dt, tbl] = arg->projs<3>();
    return tri_to_pf(type->world(), check_op_dtype_mask(n, op, dt, tbl), dt, "dtype is not supported for operation");
}

const Def* normalize_dtype_pair_mem_ty(const Def* type, const Def*, const Def* arg) {
    auto [dt_in, dt_out, list] = arg->projs<3>();
    return tri_to_ty(type->world(), check_dtype_pair_mem(dt_in, dt_out, list));
}

const Def* normalize_mk_dtype_pair_mem(const Def* type, const Def*, const Def* arg) {
    auto [dt_in, dt_out, list] = arg->projs<3>();
    return tri_to_pf(type->world(), check_dtype_pair_mem(dt_in, dt_out, list), dt_in,
                     "dtype pair is not in the supported list");
}

const Def* normalize_cast_rule_mem_ty(const Def* type, const Def*, const Def* arg) {
    auto [rule, list] = arg->projs<2>();
    return tri_to_ty(type->world(), check_cast_rule_mem(rule, list));
}

const Def* normalize_mk_cast_rule_mem(const Def* type, const Def*, const Def* arg) {
    auto [rule, list] = arg->projs<2>();
    return tri_to_pf(type->world(), check_cast_rule_mem(rule, list), rule, "cast rule is not in the supported list");
}

const Def* normalize_mma_dtype_mem_ty(const Def* type, const Def*, const Def* arg) {
    auto [quad, list] = arg->projs<2>();
    return tri_to_ty(type->world(), check_mma_dtype_mem(quad, list));
}

const Def* normalize_mk_mma_dtype_mem(const Def* type, const Def*, const Def* arg) {
    auto [quad, list] = arg->projs<2>();
    return tri_to_pf(type->world(), check_mma_dtype_mem(quad, list), quad,
                     "MMA dtype quad is not in the supported list");
}

const Def* normalize_swizzle_ok_ty(const Def* type, const Def*, const Def* arg) {
    auto [mask, dt, sw] = arg->projs<3>();
    return tri_to_ty(type->world(), check_swizzle_ok(mask, dt, sw));
}

const Def* normalize_mk_swizzle_ok(const Def* type, const Def*, const Def* arg) {
    auto [mask, dt, sw] = arg->projs<3>();
    return tri_to_pf(type->world(), check_swizzle_ok(mask, dt, sw), sw, "swizzle does not satisfy requirement");
}

const Def* normalize_mem_layout_satisfies_ty(const Def* type, const Def*, const Def* arg) {
    auto& w           = type->world();
    auto [req, dt, ml] = arg->projs<3>();
    auto [tri, _]     = check_mem_layout_satisfies(w, req, dt, ml);
    return tri_to_ty(w, tri);
}

const Def* normalize_mk_mem_layout_satisfies(const Def* type, const Def*, const Def* arg) {
    auto& w           = type->world();
    auto [req, dt, ml] = arg->projs<3>();
    auto [tri, msg]   = check_mem_layout_satisfies(w, req, dt, ml);
    return tri_to_pf(w, tri, ml, msg ? msg : "memory layout does not satisfy requirement");
}

const Def* normalize_require_cap(const Def* type, const Def* callee, const Def* arg) {
    auto& w   = type->world();
    auto T    = callee->as<App>()->arg();
    auto opt  = opt_unwrap(w, arg);
    if (!opt) return {};
    if (*opt == nullptr && T != w.sigma()) {
        arg->blame("device does not support requested capability").bail();
    }
    return *opt ? *opt : w.tuple();
}

const Def* normalize_require_no_gm_spill_ty(const Def* type, const Def*, const Def* arg) {
    auto [policy, cost] = arg->projs<2>();
    return tri_to_ty(type->world(), check_no_gm_spill(policy, cost));
}

const Def* normalize_require_no_gm_spill(const Def* type, const Def*, const Def* arg) {
    auto [policy, cost] = arg->projs<2>();
    return tri_to_pf(type->world(), check_no_gm_spill(policy, cost), cost,
                     "strict fallback policy forbids GM workspace spill");
}

const Def* normalize_copy_rel_satisfies_ty(const Def* type, const Def* callee, const Def* arg) {
    auto& w       = type->world();
    auto [rel, a] = callee->as<App>()->uncurry_args<2>();
    auto [tri, _] = check_copy_rel_satisfies(w, rel, a, arg);
    return tri_to_ty(w, tri);
}

const Def* normalize_mk_copy_rel_satisfies(const Def* type, const Def* callee, const Def* arg) {
    auto& w         = type->world();
    auto [rel, a]   = callee->as<App>()->uncurry_args<2>();
    auto [tri, msg] = check_copy_rel_satisfies(w, rel, a, arg);
    return tri_to_pf(w, tri, a, msg ? msg : "copy relation not satisfied");
}

MIM_device_NORMALIZER_IMPL

} // namespace mim::plug::device
