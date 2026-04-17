# =============================================================================
# Pigeons.jl — Challenging Examples & Tempering Diagnostics
# =============================================================================
# This script demonstrates Parallel Tempering on distributions that defeat
# plain MCMC, and shows in depth:
#
#   1.  WHY each example is hard (energy landscape / density contours)
#   2.  HOW PT solves it (index process, local barrier, restart rates)
#   3.  WHAT each temperature chain is doing (extended traces)
#   4.  REPLICA SWAP visualizations
#
# Three examples:
#   A.  3-mode 2D Gaussian mixture  — energy barriers between isolated modes
#   B.  Neal's Funnel               — extreme geometry / scale mismatch
#   C.  2D Donut (ring)             — non-convex probability mass on a manifold
#
# Prerequisites (run once in Julia REPL):
#   using Pkg
#   Pkg.add(["Pigeons","Distributions","DynamicPPL",
#            "CairoMakie","Plots","PlotlyJS",
#            "MCMCChains","StatsPlots","Statistics","Random"])
# =============================================================================

using Pigeons, Distributions, Random, Statistics, LinearAlgebra
using CairoMakie        # SVG/PDF figures
import Plots             # Pigeons' built-in PT plots use Plots.jl
import PlotlyJS         # interactive HTML (loaded lazily below)

# Utility: print a section banner
banner(s) = (println(); println("=" ^ 70); println(s); println("=" ^ 70))


# =============================================================================
# ╔══════════════════════════════════════════════════════════════════════╗
# ║  EXAMPLE A: 3-Mode 2D Gaussian Mixture                              ║
# ║                                                                      ║
# ║  Three Gaussian modes at (±4, 0) and (0, 4√3) with σ=0.6,          ║
# ║  equally weighted. The deep valleys between modes are "energy        ║
# ║  barriers". A cold chain (β≈1, near-posterior) is trapped in one    ║
# ║  mode. Hot chains (β≈0, near-prior) explore freely and carry        ║
# ║  samples across barriers via replica swaps.                          ║
# ╚══════════════════════════════════════════════════════════════════════╝
# =============================================================================

banner("EXAMPLE A: 3-Mode 2D Gaussian Mixture")

# ──────────────────────────────────────────────────────────────────────────────
# A.1  Define the log-potential
# ──────────────────────────────────────────────────────────────────────────────
const MODE_CENTERS = [[-4.0, 0.0], [4.0, 0.0], [0.0, 4.0 * sqrt(3)]]
const MODE_SIGMA   = 0.6    # tight modes → deep energy barriers

struct MixtureLogPotential end

function (::MixtureLogPotential)(x)
    log_weights = [logpdf(MvNormal(μ, MODE_SIGMA * I(2)), x)
                   for μ in MODE_CENTERS]
    return logsumexp(log_weights)   # log(⅓ * Σ N(x; μ_k, σ))
end

# logsumexp for numerical stability
function logsumexp(v)
    m = maximum(v)
    return m + log(sum(exp.(v .- m)))
end

# State initialisation and IID reference sampler (broad Gaussian prior)
Pigeons.initialization(::MixtureLogPotential, ::AbstractRNG, ::Int) = [0.0, 0.0]
function Pigeons.sample_iid!(::MixtureLogPotential, replica, ::Any)
    replica.state .= randn(replica.rng, 2) .* 8.0   # wide reference
end

struct MixtureReference end
(::MixtureReference)(x) = logpdf(MvNormal(zeros(2), 8.0 * I(2)), x)
Pigeons.initialization(::MixtureReference, rng::AbstractRNG, ::Int) = randn(rng, 2) .* 8.0
function Pigeons.sample_iid!(::MixtureReference, replica, ::Any)
    replica.state .= randn(replica.rng, 2) .* 8.0
end


# ──────────────────────────────────────────────────────────────────────────────
# A.2  Run PT — collect extended traces (all chains) + PT diagnostics
# ──────────────────────────────────────────────────────────────────────────────
pt_mix = pigeons(
    target          = MixtureLogPotential(),
    reference       = MixtureReference(),
    n_chains        = 12,   # more chains → smoother annealing path
    n_rounds        = 10,
    extended_traces = true, # <-- save samples from every temperature chain
    record          = [traces; round_trip; index_process; record_default()]
)

println("\nGlobal communication barrier Λ = ",
        round(Pigeons.global_barrier(pt_mix); digits=3))
println("n_tempered_restarts = ", Pigeons.n_tempered_restarts(pt_mix))
println("n_round_trips       = ", Pigeons.n_round_trips(pt_mix))
println("Temperature schedule (β values):")
println(round.(pt_mix.shared.tempering.schedule.grids; digits=4))


# ──────────────────────────────────────────────────────────────────────────────
# A.3  Energy landscape — what are we fighting against?
#      2D density heatmap + mode locations
# ──────────────────────────────────────────────────────────────────────────────
let
    lp  = MixtureLogPotential()
    xs  = range(-8, 8; length = 300)
    ys  = range(-4, 12; length = 300)
    Z   = [exp(lp([x, y])) for y in ys, x in xs]   # density (not log)

    fig = Figure(size = (640, 560))
    ax  = Axis(fig[1, 1];
        title  = "A: Energy Landscape — 3-Mode Mixture\n(log-density ∝ colour; barriers = dark valleys)",
        xlabel = "x₁", ylabel = "x₂"
    )
    hm = heatmap!(ax, xs, ys, Z'; colormap = :plasma)
    # Mark the three mode centres
    cx = [m[1] for m in MODE_CENTERS]
    cy = [m[2] for m in MODE_CENTERS]
    scatter!(ax, cx, cy; color = :white, markersize = 14,
             strokecolor = :black, strokewidth = 2, label = "Mode centres")
    axislegend(ax; position = :lt)
    Colorbar(fig[1, 2], hm; label = "Unnormalised density")
    CairoMakie.save("A3_energy_landscape.svg", fig)
    println("Saved: A3_energy_landscape.svg")
end


# ──────────────────────────────────────────────────────────────────────────────
# A.4  Local communication barrier — where on the β path is the barrier?
#      A tall spike near β=1 means the cold chain struggles to swap.
#      This is the PT "energy barrier" diagnostic.
# ──────────────────────────────────────────────────────────────────────────────
Plots.plotlyjs()   # switch Plots to PlotlyJS for interactive HTML
p_lcb_mix = Plots.plot(
    pt_mix.shared.tempering.communication_barriers.localbarrier;
    xlabel  = "Annealing parameter β  (0 = reference / prior, 1 = target / posterior)",
    ylabel  = "Local barrier λ(β)",
    title   = "A: Local Communication Barrier\n" *
              "Peak near β=1 → modes are 'invisible' to hot chains until β≈1",
    legend  = false,
    lw      = 2,
    color   = :firebrick
)
Plots.savefig(p_lcb_mix, "A4_local_barrier.html")
println("Saved: A4_local_barrier.html")
println("Interpret: integral of λ(β) = Λ (global barrier); area ∝ difficulty")


# ──────────────────────────────────────────────────────────────────────────────
# A.5  Index process — replica swaps over time
#      Each connected line = one replica tracking which chain slot (temperature)
#      it occupies at each iteration.
#      Slot 1 ≈ prior (hot, diffuse).  Slot n ≈ posterior (cold, sharp).
#      A 'healthy' plot: lines freely traverse all slots → good mode mixing.
#      A 'sick' plot: lines are horizontal → replicas are stuck.
# ──────────────────────────────────────────────────────────────────────────────
p_idx_mix = Plots.plot(
    pt_mix.reduced_recorders.index_process;
    title   = "A: Index Process (Replica Swap Paths)\n" *
              "Each line = 1 replica; y = chain slot (1=hot/prior … n=cold/posterior)",
    xlabel  = "Iteration (scan)",
    ylabel  = "Chain slot (temperature index)",
    legend  = false,
    alpha   = 0.7
)
Plots.savefig(p_idx_mix, "A5_index_process.html")
println("Saved: A5_index_process.html")


# ──────────────────────────────────────────────────────────────────────────────
# A.6  Extended traces: all-chains scatter coloured by temperature
#      The coldest chain (β≈1) should concentrate on the three modes.
#      The hottest chain (β≈0) should fill the whole space.
#      Intermediate chains show the gradual concentration.
# ──────────────────────────────────────────────────────────────────────────────
let
    using MCMCChains

    # Chains(pt) on an extended_traces run returns 10 chains instead of 1.
    chains_ext = Chains(pt_mix)
    n_ch       = size(chains_ext, 3)   # number of chains
    betas      = pt_mix.shared.tempering.schedule.grids

    fig = Figure(size = (900, 700))
    # Show 6 selected chains: coldest 3 + hottest 3
    selected   = vcat(1:3, (n_ch - 2):n_ch)
    titles     = ["β=$(round(betas[i]; digits=3))" for i in selected]

    for (panel_i, chain_i) in enumerate(selected)
        row = (panel_i - 1) ÷ 3 + 1
        col = (panel_i - 1) % 3 + 1
        ax  = Axis(fig[row, col];
            title  = "Chain $(chain_i)  $(titles[panel_i])",
            xlabel = "x₁", ylabel = "x₂",
            limits = (-9, 9, -5, 13)
        )
        # Extract x1, x2 for this chain
        x1 = chains_ext[:, 1, chain_i].data
        x2 = chains_ext[:, 2, chain_i].data
        scatter!(ax, x1, x2;
            color      = chain_i / n_ch,   # cold=1 (dark), hot=0 (light)
            colormap   = :viridis,
            markersize = 3,
            alpha      = 0.4
        )
        # Mark mode centres
        scatter!(ax, [m[1] for m in MODE_CENTERS], [m[2] for m in MODE_CENTERS];
            color = :red, markersize = 8, marker = :cross, strokewidth = 2
        )
    end

    Label(fig[0, :],
        "A: Per-Temperature Samples (+ red crosses = mode centres)\n" *
        "Cold chains (β≈1, top row) cluster on modes; hot chains (β≈0, bottom row) explore freely",
        fontsize = 12
    )
    CairoMakie.save("A6_all_chains_scatter.svg", fig)
    println("Saved: A6_all_chains_scatter.svg")
    println("Interpret: cold chains = concentrated; hot chains = diffuse; PT bridges them")
end


# ──────────────────────────────────────────────────────────────────────────────
# A.7  Swap acceptance rate heatmap (per adjacent chain pair)
#      Computed from the annealing schedule and local barrier.
#      Dark squares = low acceptance = high energy barrier between those two
#      chains → PT struggles there → consider adding more chains in that β range.
# ──────────────────────────────────────────────────────────────────────────────
let
    betas   = pt_mix.shared.tempering.schedule.grids
    n_ch    = length(betas)
    # Approximate per-pair acceptance ≈ exp(-ΔΛ) where ΔΛ is the local barrier
    # integrated between β_i and β_{i+1}.  We use the barrier values at the
    # midpoint of each interval as a simple approximation.
    lb      = pt_mix.shared.tempering.communication_barriers.localbarrier
    # lb is a function; sample it on a fine grid and integrate piecewise
    fine_β  = range(0, 1; length = 1000)
    lb_vals = [lb(b) for b in fine_β]

    # trapz helper
    function trapz(x, y)
        length(x) < 2 && return 0.0
        sum((x[i+1] - x[i]) * (y[i] + y[i+1]) / 2 for i in 1:length(x)-1)
    end

    # For each adjacent pair (i, i+1) integrate the local barrier
    swap_acc = Float64[]
    for i in 1:(n_ch - 1)
        lo, hi  = betas[i], betas[i + 1]
        mask    = lo .<= fine_β .<= hi
        area    = trapz(fine_β[mask], lb_vals[mask])
        push!(swap_acc, exp(-area))
    end

    fig = Figure(size = (700, 260))
    ax  = Axis(fig[1, 1];
        xlabel = "Chain pair index  (i ↔ i+1)",
        ylabel = "Estimated swap acceptance",
        title  = "A: Per-Adjacent-Pair Swap Acceptance\n" *
                 "(low value = high barrier; add chains here if < 0.2)",
        limits = (nothing, nothing, 0, 1)
    )
    barplot!(ax, 1:length(swap_acc), swap_acc;
        color = [v < 0.2 ? :firebrick : (v < 0.5 ? :orange : :steelblue)
                 for v in swap_acc]
    )
    hlines!(ax, [0.2]; linestyle = :dash, color = :black, label = "0.2 target")
    axislegend(ax; position = :lt)
    CairoMakie.save("A7_swap_acceptance_barchart.svg", fig)
    println("Saved: A7_swap_acceptance_barchart.svg")
    println("Red bars = chain pairs with low swap acceptance → energy bottleneck")
end


# =============================================================================
# ╔══════════════════════════════════════════════════════════════════════╗
# ║  EXAMPLE B: Neal's Funnel                                            ║
# ║                                                                      ║
# ║  A classic hierarchical model pathology.                             ║
# ║    v ~ Normal(0, 3)          (log-scale of the variance)             ║
# ║    x | v ~ Normal(0, exp(v/2))                                       ║
# ║                                                                      ║
# ║  The "mouth" of the funnel (large v) is wide and easy to sample.    ║
# ║  The "tip" (small v) is extremely narrow — x ≈ 0 but with tiny σ.  ║
# ║  Plain MCMC either stays in the mouth or gets stuck in the tip.      ║
# ║  The energy barrier here comes from the geometric difficulty, not    ║
# ║  from separated modes.                                               ║
# ╚══════════════════════════════════════════════════════════════════════╝
# =============================================================================

banner("EXAMPLE B: Neal's Funnel")

struct FunnelLogPotential end
function (::FunnelLogPotential)(x)
    v  = x[1]                            # log-variance
    xs = @view x[2:end]                  # latent variables
    σ  = exp(v / 2)
    logpdf(Normal(0, 3), v) + sum(logpdf.(Normal(0, σ), xs))
end
Pigeons.initialization(::FunnelLogPotential, ::AbstractRNG, ::Int) = zeros(6)

struct FunnelReference end
function (::FunnelReference)(x)
    logpdf(Normal(0, 3), x[1]) + sum(logpdf.(Normal(0, 3), @view x[2:end]))
end
Pigeons.initialization(::FunnelReference, rng::AbstractRNG, ::Int) = randn(rng, 6) .* 3
function Pigeons.sample_iid!(::FunnelReference, replica, ::Any)
    replica.state .= randn(replica.rng, 6) .* 3
end

pt_fun = pigeons(
    target          = FunnelLogPotential(),
    reference       = FunnelReference(),
    n_chains        = 12,
    n_rounds        = 10,
    extended_traces = true,
    record          = [traces; round_trip; index_process; record_default()]
)

println("\nFunnel — Λ = ", round(Pigeons.global_barrier(pt_fun); digits=3))
println("Funnel — restarts = ", Pigeons.n_tempered_restarts(pt_fun))


# B.1  Energy landscape for the funnel (v vs x₁ slice)
let
    xs   = range(-8, 8; length = 300)
    vs   = range(-6, 6; length = 300)
    lp   = FunnelLogPotential()
    Z    = [exp(lp([v, x, 0.0, 0.0, 0.0, 0.0])) for x in xs, v in vs]
    Z   .= Z ./ maximum(Z)                  # normalise for display

    fig  = Figure(size = (640, 500))
    ax   = Axis(fig[1, 1];
        title  = "B: Neal's Funnel — density slice (x₁ vs v)\n" *
                 "Tip (v small) = extremely narrow; mouth (v large) = wide",
        xlabel = "v  (log-variance)",
        ylabel = "x₁"
    )
    hm = heatmap!(ax, vs, xs, Z'; colormap = :inferno)
    Colorbar(fig[1, 2], hm; label = "Normalised density")
    CairoMakie.save("B1_funnel_landscape.svg", fig)
    println("Saved: B1_funnel_landscape.svg")
end


# B.2  Local barrier — geometry bottleneck shows up as a broad hump
p_lcb_fun = Plots.plot(
    pt_fun.shared.tempering.communication_barriers.localbarrier;
    xlabel  = "β",
    ylabel  = "λ(β)",
    title   = "B: Funnel Local Communication Barrier\n" *
              "Broad hump = geometry mismatch, not a discrete mode barrier",
    legend  = false, lw = 2, color = :darkorange
)
Plots.savefig(p_lcb_fun, "B2_funnel_local_barrier.html")
println("Saved: B2_funnel_local_barrier.html")


# B.3  Index process
p_idx_fun = Plots.plot(
    pt_fun.reduced_recorders.index_process;
    title   = "B: Funnel Index Process\n" *
              "Watch for replicas trapped near cold chain (tip of funnel)",
    xlabel  = "Iteration",
    ylabel  = "Chain slot",
    legend  = false, alpha = 0.7
)
Plots.savefig(p_idx_fun, "B3_funnel_index_process.html")
println("Saved: B3_funnel_index_process.html")


# B.4  Extended traces: how each chain sees v (the funnel neck parameter)
let
    using MCMCChains
    chains_fun = Chains(pt_fun)
    n_ch       = size(chains_fun, 3)
    betas      = pt_fun.shared.tempering.schedule.grids

    fig = Figure(size = (900, 500))
    for (panel, chain_i) in enumerate(1:n_ch)
        row = (panel - 1) ÷ 6 + 1
        col = (panel - 1) % 6 + 1
        ax  = Axis(fig[row, col];
            title  = "β=$(round(betas[chain_i]; digits=2))",
            xlabel = "v",
            xticklabelsize = 8, yticklabelsize = 8
        )
        v_samples = chains_fun[:, 1, chain_i].data   # first dim = v
        density!(ax, v_samples; color = (:steelblue, 0.5), strokewidth = 1)
    end
    Label(fig[0, :],
        "B: Marginal of v across all temperature chains\n" *
        "Cold (β≈1): concentrated near 0. Hot (β≈0): matches N(0,3) reference.",
        fontsize = 11
    )
    CairoMakie.save("B4_funnel_all_chains_v.svg", fig)
    println("Saved: B4_funnel_all_chains_v.svg")
end


# =============================================================================
# ╔══════════════════════════════════════════════════════════════════════╗
# ║  EXAMPLE C: 2D Donut / Ring Distribution                            ║
# ║                                                                      ║
# ║  Probability mass concentrated on a thin ring of radius R.           ║
# ║    log π(x) ∝ -( ‖x‖ - R )² / (2σ²)                               ║
# ║                                                                      ║
# ║  A single-chain sampler starting at the origin cannot find the       ║
# ║  ring without proposing large jumps; once on the ring it cannot      ║
# ║  traverse the empty interior.  PT's hot chains explore the interior  ║
# ║  and let replicas find the ring, then cold chains refine on it.      ║
# ╚══════════════════════════════════════════════════════════════════════╝
# =============================================================================

banner("EXAMPLE C: 2D Donut / Ring Distribution")

const RING_R = 5.0   # ring radius
const RING_S = 0.4   # ring width (σ)

struct DonutLogPotential end
function (::DonutLogPotential)(x)
    r = sqrt(x[1]^2 + x[2]^2)
    return -0.5 * ((r - RING_R) / RING_S)^2
end
Pigeons.initialization(::DonutLogPotential, ::AbstractRNG, ::Int) = [RING_R, 0.0]

struct DonutReference end
(::DonutReference)(x) = logpdf(MvNormal(zeros(2), (RING_R + 1.0) * I(2)), x)
Pigeons.initialization(::DonutReference, rng::AbstractRNG, ::Int) =
    randn(rng, 2) .* (RING_R + 1.0)
function Pigeons.sample_iid!(::DonutReference, replica, ::Any)
    replica.state .= randn(replica.rng, 2) .* (RING_R + 1.0)
end

pt_donut = pigeons(
    target          = DonutLogPotential(),
    reference       = DonutReference(),
    n_chains        = 14,
    n_rounds        = 10,
    extended_traces = true,
    record          = [traces; round_trip; index_process; record_default()]
)

println("\nDonut — Λ = ", round(Pigeons.global_barrier(pt_donut); digits=3))
println("Donut — restarts = ", Pigeons.n_tempered_restarts(pt_donut))


# C.1  Energy landscape — the donut
let
    xs = range(-8, 8; length = 300)
    ys = range(-8, 8; length = 300)
    lp = DonutLogPotential()
    Z  = [exp(lp([x, y])) for y in ys, x in xs]

    fig = Figure(size = (620, 520))
    ax  = Axis(fig[1, 1];
        title  = "C: Donut Energy Landscape\n" *
                 "(ring of high density; empty interior is the energy barrier)",
        xlabel = "x₁", ylabel = "x₂",
        aspect = DataAspect()
    )
    hm = heatmap!(ax, xs, ys, Z'; colormap = :viridis)
    Colorbar(fig[1, 2], hm; label = "Unnormalised density")
    CairoMakie.save("C1_donut_landscape.svg", fig)
    println("Saved: C1_donut_landscape.svg")
end


# C.2  Local barrier and index process (same pattern as above)
p_lcb_don = Plots.plot(
    pt_donut.shared.tempering.communication_barriers.localbarrier;
    xlabel = "β", ylabel = "λ(β)",
    title  = "C: Donut Local Communication Barrier",
    legend = false, lw = 2, color = :purple
)
Plots.savefig(p_lcb_don, "C2_donut_local_barrier.html")

p_idx_don = Plots.plot(
    pt_donut.reduced_recorders.index_process;
    title  = "C: Donut Index Process",
    xlabel = "Iteration", ylabel = "Chain slot",
    legend = false, alpha = 0.6
)
Plots.savefig(p_idx_don, "C3_donut_index_process.html")
println("Saved: C2_donut_local_barrier.html")
println("Saved: C3_donut_index_process.html")


# C.3  Extended traces: cold chain finds the ring; hot chain fills the disc
let
    using MCMCChains
    chains_don = Chains(pt_donut)
    n_ch       = size(chains_don, 3)
    betas      = pt_donut.shared.tempering.schedule.grids

    # Pick 4 chains evenly spaced: coldest, 2 intermediate, hottest
    pick   = [1, round(Int, n_ch/3), round(Int, 2*n_ch/3), n_ch]
    labels = ["β=$(round(betas[i]; digits=2))" for i in pick]
    colors = [:firebrick, :darkorange, :steelblue, :gray50]

    fig = Figure(size = (820, 200))
    for (j, (chain_i, lab, col)) in enumerate(zip(pick, labels, colors))
        ax = Axis(fig[1, j];
            title  = lab,
            xlabel = "x₁", ylabel = "x₂",
            aspect = DataAspect(),
            limits = (-9, 9, -9, 9)
        )
        x1 = chains_don[:, 1, chain_i].data
        x2 = chains_don[:, 2, chain_i].data
        scatter!(ax, x1, x2; color = (col, 0.3), markersize = 3)
    end
    Label(fig[0, :],
        "C: Donut samples per chain  →  cold (β≈1): on the ring; hot (β≈0): spreads across disc",
        fontsize = 11
    )
    CairoMakie.save("C4_donut_chain_scatter.svg", fig)
    println("Saved: C4_donut_chain_scatter.svg")
end


# =============================================================================
# SYNTHESIS: Side-by-side barrier comparison across all three examples
# =============================================================================
banner("SYNTHESIS: Barrier Comparison Across All Three Examples")

let
    fig = Figure(size = (900, 380))
    examples = [
        (pt_mix,   "A: 3-Mode Mixture\n(sharp peaks = separated modes)", :firebrick),
        (pt_fun,   "B: Neal's Funnel\n(broad hump = geometry challenge)", :darkorange),
        (pt_donut, "C: Donut\n(single peak = ring-to-disc transition)",   :purple)
    ]
    for (j, (pt, ttl, col)) in enumerate(examples)
        lb  = pt.shared.tempering.communication_barriers.localbarrier
        βs  = range(0.0, 1.0; length = 200)
        lbv = [lb(b) for b in βs]
        ax  = Axis(fig[1, j];
            title  = ttl,
            xlabel = "β",
            ylabel = j == 1 ? "λ(β)" : "",
            titlesize = 12
        )
        lines!(ax, collect(βs), lbv; color = col, linewidth = 2.5)
        # Fill area under curve to emphasise total barrier = Λ
        band!(ax, collect(βs), zeros(length(βs)), lbv;
              color = (col, 0.20))
        text!(ax, 0.5, maximum(lbv) * 0.8;
              text = "Λ=$(round(Pigeons.global_barrier(pt); digits=2))",
              align = (:center, :center), fontsize = 12, color = col
        )
    end
    Label(fig[0, :],
        "Local Communication Barriers — area = Λ (global barrier) = total PT difficulty",
        fontsize = 13
    )
    CairoMakie.save("SYNTHESIS_barrier_comparison.svg", fig)
    println("Saved: SYNTHESIS_barrier_comparison.svg")
    println("""
    Interpret:
      Tall, narrow peak  → abrupt transition (hard energy barriers between modes)
      Broad, smooth hump → gradual geometry difficulty (funnel, scale mismatch)
      Area under curve   → Λ;  optimal n_chains ≈ 2Λ
    """)
end


# =============================================================================
# SYNTHESIS: Round-trip rates over rounds — convergence check
# =============================================================================
#
# A useful check: are we getting enough tempered restarts per scan?
# More restarts = better mode exploration.  A flat rate after many rounds
# means PT has converged; a growing rate might mean more rounds are needed.

banner("SYNTHESIS: Restart Rates")

for (name, pt) in [("Mixture", pt_mix), ("Funnel", pt_fun), ("Donut", pt_donut)]
    n_sc   = 2^pt.inputs.n_rounds
    n_rest = Pigeons.n_tempered_restarts(pt)
    n_rt   = Pigeons.n_round_trips(pt)
    println(rpad("$name:", 12),
            " restarts/scan = ", rpad(round(n_rest / n_sc; digits=4), 8),
            "  round_trips = ", n_rt,
            "  Λ = ", round(Pigeons.global_barrier(pt); digits=3))
end


# =============================================================================
# OUTPUT FILE SUMMARY
# =============================================================================
println()
println("=" ^ 70)
println("All output files:")
println("  A3_energy_landscape.svg         — 3-mode density heatmap")
println("  A4_local_barrier.html           — A: local communication barrier")
println("  A5_index_process.html           — A: replica swap path trajectories")
println("  A6_all_chains_scatter.svg       — A: per-temperature 2D scatter (6 chains)")
println("  A7_swap_acceptance_barchart.svg — A: per-pair swap acceptance rates")
println("  B1_funnel_landscape.svg         — B: Neal's funnel density")
println("  B2_funnel_local_barrier.html    — B: local barrier (geometry hump)")
println("  B3_funnel_index_process.html    — B: replica paths")
println("  B4_funnel_all_chains_v.svg      — B: marginal of v across all chains")
println("  C1_donut_landscape.svg          — C: donut density ring")
println("  C2_donut_local_barrier.html     — C: local barrier")
println("  C3_donut_index_process.html     — C: replica paths")
println("  C4_donut_chain_scatter.svg      — C: ring concentrating with β")
println("  SYNTHESIS_barrier_comparison.svg — all three barriers side-by-side")
println("=" ^ 70)
