# GW spectrum Δ(k/β, v) in the envelope approximation, from
#   R. Jinno & M. Takimoto, "Gravitational waves from bubble collisions:
#   analytic derivation", arXiv:1605.01403 (PRD 95, 024009).
#
# Implements the finite-velocity single- and double-bubble spectra
# (arXiv v2 labels eq:Delta_single_v / eq:Delta_double_v; eqs. (70), (71) in
# the numbering referred to here). For v = 1 they reduce to eq:Delta_single /
# eq:Delta_double.
#
#   Δ^{(s)} = v³k³/(12π) ∫₀^∞ dt_d ∫_{t_d}^∞ dr  e^{-r/2} cos(k t_d) / (r³ 𝓘(t_d,r))
#             × [ j₀(vkr) F₀ + j₁(vkr)/(vkr) F₁ + j₂(vkr)/(v²k²r²) F₂ ]
#
#   Δ^{(d)} = v³k³/(96π) ∫₀^∞ dt_d ∫_{t_d}^∞ dr  e^{-r} cos(k t_d) / (r⁴ 𝓘(t_d,r)²)
#             × j₂(vkr)/(v²k²r²) G(t_d,r) G(-t_d,r)
#
#   Δ = Δ^{(s)} + Δ^{(d)}
#
# Every quantity is in units of β: pass k/β, and t_d, r are β t_d, β r.
# The integral over T = (t_x+t_y)/2 has already been done analytically in the
# paper, so only the 2D (t_d, r) integral remains.
#
# The building blocks (𝓘, F₀, F₁, F₂, G and the j's) come from the verified
# JapaneseFormula.jl and are not redefined here.

include(joinpath(@__DIR__, "JapaneseFormula.jl"))

using QuadGK

export compute_Delta, compute_Delta_single, compute_Delta_double

# Cut-offs of the semi-infinite integrals. The integrands fall off like
# e^{-r/2} / 𝓘 ~ e^{-r/2 - t_d/2} (single) and e^{-r} / 𝓘² ~ e^{-r - t_d} (double),
# times polynomials of degree ≤ 5 in r, t_d. They are negligible past these
# values (e^{-40}·80⁵ ~ 1e-8 relative to O(1) values near the origin; the
# relative contribution is smaller still).
const DELTA_TD_MAX = 50.0   # upper limit of t_d   (e^{-t_d} t_d⁵ ~ 1e-13 at 50)
const DELTA_R_SPAN = 80.0   # r ∈ [t_d, t_d + DELTA_R_SPAN]  (e^{-r/2} r⁵ ~ 1e-8 at 80)

# Tolerances. At large k the outer t_d integral cancels strongly
# (cos(k t_d) against a slowly varying envelope), so the result can be ~k⁻⁴
# smaller than ∫|integrand|. The inner integral must therefore be much more
# accurate than the outer target, or the outer quadrature chases inner noise
# and never converges. The maxevals caps bound the run time of each call.
const DELTA_RTOL_R      = 1e-10
const DELTA_RTOL_TD     = 1e-4
const DELTA_MAXEVALS_R  = 10^5
const DELTA_MAXEVALS_TD = 2 * 10^4

# Inner integrand of Δ^{(s)} at fixed (t_d, r), without cos(k t_d) and prefactor.
function delta_single_r_integrand(r, td, vk)
    x = vk * r
    bracket = safe_j0(x) * F0(r, td) +
              safe_j1_div_x(x) * F1(r, td) +
              safe_j2_div_x2(x) * F2(r, td)
    return exp(-r / 2) / (r^3 * I_geom(td, r)) * bracket
end

# Inner integrand of Δ^{(d)} at fixed (t_d, r), without cos(k t_d) and prefactor.
function delta_double_r_integrand(r, td, vk)
    x = vk * r
    return exp(-r) / (r^4 * I_geom(td, r)^2) * safe_j2_div_x2(x) *
           G_poly(td, r) * G_poly(-td, r)
end

# ∫₀^{TD_MAX} dt_d cos(k t_d) ∫_{t_d}^{t_d+R_SPAN} dr f(r, t_d, vk)
function delta_2d_integral(f, k, v; rtol_r, rtol_td, td_max, r_span,
                           maxevals_r, maxevals_td)
    vk = v * k
    function td_integrand(td)
        inner, _ = quadgk(r -> f(r, td, vk), td, td + r_span;
                          rtol=rtol_r, maxevals=maxevals_r)
        return cos(k * td) * inner
    end
    val, err = quadgk(td_integrand, 0.0, td_max; rtol=rtol_td, maxevals=maxevals_td)
    if !(err ≤ rtol_td * abs(val))
        @warn "JapaneseDeltaFormula: t_d integral not converged at k/β = $k (relative error estimate $(err / abs(val)))"
    end
    return val
end

const DELTA_DEFAULTS = (rtol_r=DELTA_RTOL_R, rtol_td=DELTA_RTOL_TD,
                        td_max=DELTA_TD_MAX, r_span=DELTA_R_SPAN,
                        maxevals_r=DELTA_MAXEVALS_R, maxevals_td=DELTA_MAXEVALS_TD)

"""
    compute_Delta_single(k; v=1.0, kwargs...)

Single-bubble spectrum Δ^{(s)}(k/β, v), where `k` is already k/β.
Keyword overrides: rtol_r, rtol_td, td_max, r_span, maxevals_r, maxevals_td.
"""
function compute_Delta_single(k; v=1.0, kwargs...)
    k ≤ 0 && return 0.0
    I = delta_2d_integral(delta_single_r_integrand, k, v; DELTA_DEFAULTS..., kwargs...)
    return v^3 * k^3 / (12π) * I
end

"""
    compute_Delta_double(k; v=1.0, kwargs...)

Double-bubble spectrum Δ^{(d)}(k/β, v), where `k` is already k/β.
Keyword overrides: rtol_r, rtol_td, td_max, r_span, maxevals_r, maxevals_td.
"""
function compute_Delta_double(k; v=1.0, kwargs...)
    k ≤ 0 && return 0.0
    I = delta_2d_integral(delta_double_r_integrand, k, v; DELTA_DEFAULTS..., kwargs...)
    return v^3 * k^3 / (96π) * I
end

"""
    compute_Delta(k; v=1.0, kwargs...)

Total spectrum Δ(k/β, v) = Δ^{(s)} + Δ^{(d)}, where `k` is already k/β.
The normalization matches eq. (24) of the paper:
    Δ = 3β²k³/(4π²κ²ρ₀²) ∫∫ dt_x dt_y cos(k(t_x−t_y)) Π(t_x,t_y,k).
"""
compute_Delta(k; kwargs...) = compute_Delta_single(k; kwargs...) +
                              compute_Delta_double(k; kwargs...)
