# =============================================================================
# Pigeons.jl Tutorial
# =============================================================================
# Pigeons.jl implements Non-Reversible Parallel Tempering (NRPT) for
# sampling from challenging posterior distributions and estimating
# normalization constants (marginal likelihoods).
#
# Key ideas:
#   - Parallel Tempering (PT) runs multiple "chains" (replicas) at different
#     "temperatures", from the prior (reference) to the posterior (target).
#   - Chains periodically swap states, allowing the sampler to escape local
#     modes and explore multi-modal distributions.
#   - As a by-product, PT estimates log(Z), the log normalization constant.
#
# Documentation: https://pigeons.run/dev/
# Paper: https://arxiv.org/abs/2308.09769
# =============================================================================


# =============================================================================
# SECTION 0: Installation
# =============================================================================
# Run these once from the Julia REPL (not inside the script):
#
#   using Pkg
#   Pkg.add("Pigeons")
#   Pkg.add("Turing")          # for Bayesian modelling via @model macro
#   Pkg.add("DynamicPPL")      # Turing's model internals (often auto-installed)
#   Pkg.add("Distributions")   # probability distributions
#   Pkg.add("MCMCChains")      # chain/posterior summaries
#   Pkg.add("StatsPlots")      # trace and density plots (uses Plots.jl backend)
#   Pkg.add("Plots")           # base Plots.jl (for PT-specific diagnostic plots)
#   Pkg.add("PlotlyJS")        # interactive HTML plots backend (optional)
#   Pkg.add("CairoMakie")      # publication-quality SVG/PDF figures
#   Pkg.add("PairPlots")       # corner / pair plots (requires Julia ≥ 1.9)
#   Pkg.add("InferenceReport") # one-command HTML report from Pigeons output
#   Pkg.add("Random")          # random number utilities
#   Pkg.add("Statistics")      # mean, quantile, std


# =============================================================================
# SECTION 1: Basic Usage — Built-in Toy Target
# =============================================================================
# The simplest way to start: use one of Pigeons' built-in toy targets.
# toy_mvn_target(d) is a d-dimensional multivariate normal.

using Pigeons

println("=" ^ 60)
println("SECTION 1: Toy Multivariate Normal (100 dimensions)")
println("=" ^ 60)

# Run PT with 10 chains (n_chains) for 10 rounds (n_rounds).
# Each round doubles the number of iterations: round k uses 2^k scans.
pt_toy = pigeons(target = toy_mvn_target(100))

# The printed table columns:
#   scans       — total number of sweeps
#   Λ           — expected number of chain rejections (lower = better mixing)
#   time(s)     — wall-clock time for this round
#   allc(B)     — memory allocated
#   log(Z₁/Z₀) — log normalisation constant ratio (stepping-stone estimator)
#   min(α)      — minimum swap acceptance rate across adjacent chains
#   mean(α)     — mean swap acceptance rate (target ≈ 0.2 is typical)


# =============================================================================
# SECTION 2: Turing.jl Model as Input
# =============================================================================
# Pigeons integrates with Turing.jl: define a @model and wrap it in
# TuringLogPotential to use it as a pigeons target.
#
# Example: Binomial likelihood with an unidentifiable product parameterisation.
#   n_successes ~ Binomial(n_trials, p1 * p2),  p1,p2 ~ Uniform(0,1)
# The product p = p1*p2 is identifiable but (p1,p2) individually are not,
# creating a curved ridge in the posterior — a hard case for simple MCMC.

using DynamicPPL, Distributions

println()
println("=" ^ 60)
println("SECTION 2: Turing.jl Model (Unidentifiable Beta-Binomial)")
println("=" ^ 60)

DynamicPPL.@model function unid_model(n_trials, n_successes)
    p1 ~ Uniform(0, 1)
    p2 ~ Uniform(0, 1)
    n_successes ~ Binomial(n_trials, p1 * p2)
    return n_successes
end

# Wrap in TuringLogPotential so Pigeons can evaluate the log-posterior.
# The prior is used automatically as the reference distribution.
my_target = TuringLogPotential(unid_model(100, 50))

# Run PT and record traces so we can inspect posterior samples later.
pt_turing = pigeons(
    target  = my_target,
    record  = [traces; record_default()]   # save samples + default diagnostics
)


# --- 2a: Summarise the posterior ---
# sample_array returns an (n_samples × n_params × 1) array.
arr = sample_array(pt_turing)
println("\nPosterior sample array size (n_samples × n_params × 1):")
println(size(arr))   # e.g. (1024, 3, 1) — p1, p2, log_density

# Parameter names stored alongside the samples:
println("\nSample names:", sample_names(pt_turing))

# Quick posterior means:
mean_p1 = mean(arr[:, 1, 1])
mean_p2 = mean(arr[:, 2, 1])
println("\nPosterior mean  p1 ≈ ", round(mean_p1; digits=3))
println("Posterior mean  p2 ≈ ", round(mean_p2; digits=3))
println("Posterior mean p1*p2 ≈ ", round(mean_p1 * mean_p2; digits=3),
        "  (truth: 0.5)")


# --- 2b: MCMCChains for richer summaries ---
# If MCMCChains is installed you can convert directly to a Chains object.
try
    using MCMCChains
    chains = Chains(pt_turing)
    println("\nMCMCChains summary:")
    println(chains)
catch
    println("\n(Install MCMCChains for richer chain summaries)")
end


# --- 2c: Normalization constant (log marginal likelihood) ---
# The stepping-stone estimator gives log(Z_target / Z_reference).
# For Turing models the reference is the prior (Z_reference = 1), so
# stepping_stone(pt) ≈ log(marginal likelihood).
log_Z = stepping_stone(pt_turing)
println("\nlog(Z) [marginal likelihood] ≈ ", round(log_Z; digits=3))


# =============================================================================
# SECTION 3: Black-Box Julia Function as Input
# =============================================================================
# When maximum flexibility or speed is needed, define the log-potential
# directly as a callable Julia struct rather than using Turing.

println()
println("=" ^ 60)
println("SECTION 3: Black-Box Julia Log-Potential")
println("=" ^ 60)

using Random

# Define the log-potential type.
struct BinomialLogPotential
    n_trials   :: Int
    n_successes :: Int
end

# Make it callable: evaluate the unnormalised log-posterior at x = [p1, p2].
function (lp::BinomialLogPotential)(x)
    p1, p2 = x
    # Enforce the support [0,1]² via -Inf guard.
    if !(0 < p1 < 1) || !(0 < p2 < 1)
        return -Inf64
    end
    p = p1 * p2
    return logpdf(Binomial(lp.n_trials, p), lp.n_successes)
end

# Tell Pigeons how to initialise state vectors for each replica.
Pigeons.initialization(::BinomialLogPotential, ::AbstractRNG, ::Int) = [0.5, 0.5]

# Supply an explicit sample_iid! so the reference (prior) can be sampled
# exactly — this improves theoretical guarantees for PT.
function Pigeons.sample_iid!(::BinomialLogPotential, replica, shared)
    rand!(replica.rng, replica.state)   # Uniform(0,1) for each component
end

# Target = posterior; reference = prior (n_successes = 0 means no likelihood).
pt_bb = pigeons(
    target    = BinomialLogPotential(100, 50),
    reference = BinomialLogPotential(0, 0),
    record    = [traces; record_default()]
)

arr_bb  = sample_array(pt_bb)
println("\nBlack-box posterior mean p1 ≈ ", round(mean(arr_bb[:, 1, 1]); digits=3))
println("Black-box posterior mean p2 ≈ ", round(mean(arr_bb[:, 2, 1]); digits=3))


# =============================================================================
# SECTION 4: Controlling PT Hyperparameters
# =============================================================================
println()
println("=" ^ 60)
println("SECTION 4: Controlling PT Hyperparameters")
println("=" ^ 60)

pt_custom = pigeons(
    target   = my_target,
    n_chains = 10,        # number of replicas (more = better annealing but slower)
    n_rounds = 8,         # run for 2^8 = 256 scans (default is 10 rounds)
    seed     = 42,        # reproducible results
    record   = [traces; record_default()]
)

println("\nFinal stepping-stone log(Z) ≈ ", round(stepping_stone(pt_custom); digits=3))


# =============================================================================
# SECTION 5: Resuming / Extending a Run
# =============================================================================
# If you want more samples after an initial run, use increment_n_rounds!
# instead of starting over from scratch.

println()
println("=" ^ 60)
println("SECTION 5: Extending a Run")
println("=" ^ 60)

pt_short = pigeons(target = my_target, n_rounds = 5, record = [traces; record_default()])
println("Before extension: $(size(sample_array(pt_short), 1)) samples")

pt_extended = pigeons(increment_n_rounds!(pt_short, 3))   # add 3 more rounds
println("After extension:  $(size(sample_array(pt_extended), 1)) samples")


# =============================================================================
# SECTION 6: Accessing Posterior Samples Manually
# =============================================================================
println()
println("=" ^ 60)
println("SECTION 6: Accessing Posterior Samples")
println("=" ^ 60)

pt_samples = pigeons(
    target  = my_target,
    n_rounds = 8,
    record  = [traces; round_trip; record_default()]
)

# get_sample returns a SampleArray — iterate or index into it.
samples = get_sample(pt_samples)
println("Number of samples: ", length(samples))
println("First sample (p1, p2, log_density): ", round.(samples[1]; digits=4))

# sample_array converts to a plain Float64 matrix for easier downstream use.
mat = sample_array(pt_samples)   # (n_samples, n_params, 1)
println("sample_array shape: ", size(mat))

# Marginal 95% credible interval for p1:
p1_sorted = sort(mat[:, 1, 1])
n = length(p1_sorted)
lo = p1_sorted[round(Int, 0.025 * n)]
hi = p1_sorted[round(Int, 0.975 * n)]
println("p1 95% credible interval: [", round(lo; digits=3), ", ", round(hi; digits=3), "]")


# =============================================================================
# SECTION 7: Multi-Threaded Parallel Tempering
# =============================================================================
# Start Julia with multiple threads to use multi-threaded PT:
#   julia --threads 4 pigeons_tutorial.jl
#
# Then simply use the same pigeons() call — it will automatically use
# all available threads for within-process parallelism.

println()
println("=" ^ 60)
println("SECTION 7: Multi-Threading")
println("=" ^ 60)
println("Julia is running with $(Threads.nthreads()) thread(s).")
println("Re-launch with: julia --threads 4  to enable multi-threaded PT.")

# For multi-threaded PT, call pigeons() exactly the same way:
# pt_mt = pigeons(target = my_target, record = [traces; record_default()])


# =============================================================================
# SECTION 8: Quick Reference Cheat-Sheet
# =============================================================================
println()
println("=" ^ 60)
println("SECTION 8: Quick Reference Cheat-Sheet")
println("=" ^ 60)
println("""
  CREATING A TARGET
    Turing model:   TuringLogPotential(my_model(data...))
    Toy MVN:        toy_mvn_target(dim)
    Black-box:      define struct + (lp::MyType)(x) + Pigeons.initialization(...)

  RUNNING PT
    pigeons(target = ..., n_chains = 10, n_rounds = 10, seed = 42,
            record = [traces; record_default()])

  RESUMING
    increment_n_rounds!(pt, k)   # add k more rounds, then call pigeons(pt)

  OUTPUTS
    stepping_stone(pt)           # log(Z) marginal likelihood estimate
    get_sample(pt)               # SampleArray of posterior draws
    sample_array(pt)             # (n_samples × n_params × 1) Float64 array
    sample_names(pt)             # parameter names
    Chains(pt)                   # MCMCChains.Chains object (needs MCMCChains)

  EXPLORERS (MCMC kernels)
    SliceSampler()               # default for discrete/mixed models
    AutoMALA()                   # gradient-based, best for continuous models

  KEY DIAGNOSTICS (printed table)
    Λ                — expected rejections (lower is better)
    mean(α)          — mean swap acceptance (ideally ~0.2)
    log(Z₁/Z₀)      — stepping-stone estimate per round

  VISUALIZATION PACKAGES
    StatsPlots       — trace plots, density plots, autocorrelation (Plots backend)
    PairPlots        — corner/pair plots (requires CairoMakie)
    CairoMakie       — ggdist-style interval plots, PPCs, custom figures
    InferenceReport  — automatic HTML report (one call: report(pt))
""")


# =============================================================================
# SECTION 9: Automated InferenceReport (one-command HTML report)
# =============================================================================
# InferenceReport generates a full web-page report that includes:
#   - Pair plots and trace plots
#   - Posterior interval summaries
#   - PT diagnostics: local barrier, swap rates, log(Z) progress, round trips
# It opens automatically in your browser when run interactively.

println()
println("=" ^ 60)
println("SECTION 9: Automated InferenceReport")
println("=" ^ 60)

try
    using InferenceReport

    pt_report = pigeons(
        target   = my_target,
        n_rounds = 10,
        record   = [traces; round_trip; record_default()]
    )

    # Generates an HTML report and opens it in the browser.
    # The report path is printed to stdout.
    report(pt_report)
    println("InferenceReport generated successfully.")
catch e
    println("InferenceReport not installed — run: Pkg.add(\"InferenceReport\")")
    println("Error: ", e)
end


# =============================================================================
# SECTION 10: Standard MCMC Plots — Traces, Densities, Autocorrelation
# =============================================================================
# These are the Julia equivalents of bayesplot::mcmc_trace / mcmc_dens in R.
# All plots use Plots.jl (via StatsPlots) and save as interactive HTML via PlotlyJS.

println()
println("=" ^ 60)
println("SECTION 10: Trace, Density & Autocorrelation Plots")
println("=" ^ 60)

try
    using MCMCChains, StatsPlots
    plotlyjs()   # interactive HTML backend; swap to gr() for PNG output

    # Shared run used for all visualisation sections below.
    pt_viz = pigeons(
        target   = my_target,
        n_rounds = 10,
        record   = [traces; round_trip; record_default()]
    )

    # Convert Pigeons output → MCMCChains.Chains (handles unconstrained→constrained)
    chains = Chains(pt_viz)
    println("\nMCMCChains summary (ESS, Rhat, quantiles):")
    println(chains)

    # --- 10a: Trace + marginal density (side-by-side, one panel per parameter) ---
    # Equivalent to bayesplot::mcmc_combo in R.
    # Left panel: MCMC trace (iteration vs sample value)
    # Right panel: marginal posterior density
    p_traces = StatsPlots.plot(chains)
    StatsPlots.savefig(p_traces, "10a_trace_and_density.html")
    println("Saved: 10a_trace_and_density.html")

    # --- 10b: Log-density trace (monitors mixing quality) ---
    # A well-mixing chain should show rapid fluctuation around a stable centre.
    # Parameters and internals (log_density) are stored in separate MCMCChains sections.
    params_section, internals_section = MCMCChains.get_sections(chains)
    p_logdens = StatsPlots.plot(internals_section)
    StatsPlots.savefig(p_logdens, "10b_log_density_trace.html")
    println("Saved: 10b_log_density_trace.html")

    # --- 10c: Autocorrelation plot ---
    # Low autocorrelation at short lags → high ESS. Slow decay → poor mixing.
    # Equivalent to bayesplot::mcmc_acf in R.
    p_acf = StatsPlots.autocorplot(chains)
    StatsPlots.savefig(p_acf, "10c_autocorrelation.html")
    println("Saved: 10c_autocorrelation.html")

    # --- 10d: Numerical diagnostics ---
    using Statistics
    println("\nHPD 95% credible intervals:")
    println(hpd(chains))
    println("\nEffective sample sizes (ESS):")
    println(ess(chains))

catch e
    println("Plotting packages not available: ", e)
end


# =============================================================================
# SECTION 11: Pair / Corner Plots
# =============================================================================
# A pair plot shows the joint posterior for every pair of parameters.
# For the unidentifiable model the joint (p1, p2) forms a curved ridge —
# this is invisible in marginal plots but plainly visible in a pair plot.
# Equivalent to pairs(posterior_samples) or bayesplot::mcmc_pairs in R.

println()
println("=" ^ 60)
println("SECTION 11: Pair / Corner Plots (PairPlots + CairoMakie)")
println("=" ^ 60)

try
    using CairoMakie, PairPlots, MCMCChains

    # Reuse pt_viz from Section 10 if it is still in scope; otherwise re-run.
    pt_pair = isdefined(Main, :pt_viz) ? pt_viz :
        pigeons(target = my_target, n_rounds = 10,
                record = [traces; round_trip; record_default()])

    chains_pair = Chains(pt_pair)

    # PairPlots works directly with MCMCChains.Chains objects.
    # Each diagonal cell shows the marginal posterior density.
    # Off-diagonal cells show 2-D joint densities.
    # The curved ridge in (p1,p2) reveals the unidentifiability.
    fig_pair = PairPlots.pairplot(chains_pair)
    CairoMakie.save("11_pair_plot.svg", fig_pair)
    println("Saved: 11_pair_plot.svg")
    println("Tip: the curved ridge in the (p1,p2) panel shows the unidentifiability.")

catch e
    println("PairPlots/CairoMakie not available — run: Pkg.add([\"CairoMakie\",\"PairPlots\"])")
    println("Error: ", e)
end


# =============================================================================
# SECTION 12: Parallel Tempering–Specific Diagnostics
# =============================================================================
# These plots are unique to PT and tell you about the temperature ladder and
# how well information is being communicated across chains.

println()
println("=" ^ 60)
println("SECTION 12: PT-Specific Diagnostics")
println("=" ^ 60)

try
    using Plots   # NB: Pigeons' built-in plot() dispatch targets Plots.jl
    plotlyjs()

    # --- 12a: Global communication barrier ---
    # Λ measures the expected number of full reference↔target trips a chain fails
    # to complete per scan. Optimal n_chains ≈ 2*Λ (theory: Syed et al. 2021).
    pt_diag = isdefined(Main, :pt_viz) ? pt_viz :
        pigeons(target = my_target, n_rounds = 10,
                record = [traces; round_trip; record_default()])

    lambda = Pigeons.global_barrier(pt_diag)
    println("\nGlobal communication barrier Λ = ", round(lambda; digits=3))
    println("Suggested n_chains = ", ceil(Int, 2 * lambda),
            " (current = ", pt_diag.inputs.n_chains, ")")

    # --- 12b: Local communication barrier ---
    # The local barrier λ(β) is the per-temperature density of communication
    # cost as a function of the annealing parameter β ∈ [0,1].
    # A spike near β=0 suggests the prior-to-posterior path is abrupt —
    # consider a variational reference (GaussianReference()) to smooth it.
    p_lcb = Plots.plot(
        pt_diag.shared.tempering.communication_barriers.localbarrier;
        xlabel = "Annealing parameter β",
        ylabel = "Local barrier λ(β)",
        title  = "Local Communication Barrier",
        legend = false
    )
    Plots.savefig(p_lcb, "12b_local_barrier.html")
    println("Saved: 12b_local_barrier.html")
    println("Interpret: a sharp peak near β=0 → add a variational reference")

    # --- 12c: Index process (chain-to-temperature assignment over time) ---
    # Each line tracks one *replica* as it travels through the temperature ladder.
    # A healthy index process shows replicas traversing all temperatures.
    # Stagnation (a replica stuck at one temperature) indicates poor mixing.
    pt_idx = pigeons(
        target   = my_target,
        n_rounds = 6,
        record   = [index_process; record_default()]   # lightweight recorder
    )
    p_idx = Plots.plot(
        pt_idx.reduced_recorders.index_process;
        xlabel = "Iteration",
        ylabel = "Chain index (1 = reference, n = target)",
        title  = "Index Process: replica paths through temperature ladder"
    )
    Plots.savefig(p_idx, "12c_index_process.html")
    println("Saved: 12c_index_process.html")
    println("Interpret: replicas should travel freely between chain 1 (prior) and chain n (posterior)")

    # --- 12d: Round trips and tempered restarts ---
    # A "tempered restart" = a sample from the reference percolates all the way
    # to the target chain — equivalent to a global mode jump.
    # More restarts per unit time = better exploration of multi-modal posteriors.
    n_restarts  = Pigeons.n_tempered_restarts(pt_diag)
    n_roundtrps = Pigeons.n_round_trips(pt_diag)
    n_scans     = 2^pt_diag.inputs.n_rounds
    println("\nTempered restarts: ", n_restarts, " / ", n_scans, " scans",
            "  (rate = ", round(n_restarts / n_scans; digits=4), " per scan)")
    println("Round trips:       ", n_roundtrps)

catch e
    println("Plots.jl not available or PT diagnostics error: ", e)
end


# =============================================================================
# SECTION 13: ggdist-Style Posterior Interval Plots (CairoMakie)
# =============================================================================
# R's ggdist::stat_halfeye / stat_interval has no direct Julia equivalent,
# but the same information can be assembled manually with CairoMakie:
#   - Nested horizontal interval bars (95 / 80 / 50 % credible intervals)
#   - Half-violin densities (kernel density on top, intervals below)
#   - Forest plot of multiple parameters on one axis

println()
println("=" ^ 60)
println("SECTION 13: ggdist-Style Posterior Summaries (CairoMakie)")
println("=" ^ 60)

try
    using CairoMakie, Statistics

    pt_gd = isdefined(Main, :pt_viz) ? pt_viz :
        pigeons(target = my_target, n_rounds = 10,
                record = [traces; record_default()])

    mat  = sample_array(pt_gd)
    p1_s = mat[:, 1, 1]
    p2_s = mat[:, 2, 1]

    params     = ["p1", "p2"]
    all_samps  = [p1_s, p2_s]
    # Quantile levels for nested intervals (matching ggdist defaults)
    ci_levels  = [(0.025, 0.975), (0.10, 0.90), (0.25, 0.75)]
    ci_colors  = [(:steelblue, 0.25), (:steelblue, 0.50), (:steelblue, 0.80)]
    ci_widths  = [16, 10, 5]

    # --- 13a: Forest / interval plot (analogous to ggdist::stat_interval) ---
    fig1 = Figure(size = (700, 260))
    ax1  = Axis(fig1[1, 1];
        xlabel  = "Parameter value",
        yticks  = (1:2, reverse(params)),
        title   = "Posterior Credible Intervals  [95% / 80% / 50%]",
        yminorticksvisible = false
    )

    for (yi, samps) in enumerate(reverse(all_samps))   # p2 on row 1, p1 on row 2
        med = median(samps)
        for ((lo_q, hi_q), col, lw) in zip(ci_levels, ci_colors, ci_widths)
            lo = quantile(samps, lo_q)
            hi = quantile(samps, hi_q)
            # rangebars with direction=:x draws horizontal intervals
            rangebars!(ax1, [yi], [lo], [hi];
                direction = :x,
                color     = col,
                linewidth = lw
            )
        end
        # Median dot
        scatter!(ax1, [med], [yi];
            color       = :white,
            strokecolor = :steelblue,
            strokewidth = 2,
            markersize  = 10
        )
    end

    # Manually build a legend
    elem95 = PolyElement(color = (:steelblue, 0.25))
    elem80 = PolyElement(color = (:steelblue, 0.50))
    elem50 = PolyElement(color = (:steelblue, 0.80))
    Legend(fig1[1, 2],
        [elem95, elem80, elem50],
        ["95% CI", "80% CI", "50% CI"];
        framevisible = false
    )

    CairoMakie.save("13a_forest_plot.svg", fig1)
    println("Saved: 13a_forest_plot.svg")

    # --- 13b: Half-violin + interval (halfeye analog) ---
    # Top half: kernel density estimate; bottom markers: median + 95% CI
    fig2 = Figure(size = (700, 400))
    ax2  = Axis(fig2[1, 1];
        ylabel = "Parameter",
        xlabel = "Posterior sample value",
        yticks = (1:2, ["p2", "p1"]),
        title  = "Half-Eye Plot  (density + intervals)"
    )

    pal = [:steelblue, :coral]
    for (yi, (samps, col)) in enumerate(zip([p2_s, p1_s], pal))
        # Half violin — only right/upper half of the symmetric violin
        violin!(ax2, fill(yi, length(samps)), samps;
            orientation = :horizontal,
            side        = :top,           # draw above the axis spine
            color       = (col, 0.55),
            strokewidth = 1,
            strokecolor = col
        )
        # Overlay 95% CI bar and median dot below the density
        lo95, hi95 = quantile(samps, 0.025), quantile(samps, 0.975)
        lo50, hi50 = quantile(samps, 0.25),  quantile(samps, 0.75)
        med        = median(samps)
        rangebars!(ax2, [yi], [lo95], [hi95]; direction = :x, linewidth = 3,  color = col)
        rangebars!(ax2, [yi], [lo50], [hi50]; direction = :x, linewidth = 7,  color = col)
        scatter!(ax2, [med], [yi]; markersize = 10, color = :white,
                 strokecolor = col, strokewidth = 2)
    end

    CairoMakie.save("13b_halfeye.svg", fig2)
    println("Saved: 13b_halfeye.svg")
    println("Tip: horizontal half-violin = density; bar below = 95/50% CI; dot = median")

    # --- 13c: Density ridge plot (multiple parameters overlaid) ---
    # Like ggridges::geom_density_ridges in R.
    fig3 = Figure(size = (700, 400))
    ax3  = Axis(fig3[1, 1];
        xlabel = "Value",
        ylabel = "Parameter",
        yticks = (1:2, ["p2", "p1"]),
        title  = "Posterior Density Ridges"
    )
    for (yi, (samps, col)) in enumerate(zip([p2_s, p1_s], pal))
        density!(ax3, samps;
            offset    = Float64(yi),   # shift each ridge up by its index
            color     = (col, 0.45),
            strokecolor = col,
            strokewidth = 1.5
        )
    end
    CairoMakie.save("13c_density_ridges.svg", fig3)
    println("Saved: 13c_density_ridges.svg")

catch e
    println("CairoMakie not available — run: Pkg.add(\"CairoMakie\")")
    println("Error: ", e)
end


# =============================================================================
# SECTION 14: Posterior Predictive Checks (PPC)
# =============================================================================
# A PPC asks: if the model is correct, would it predict data like what we
# observed? We draw parameter values from the posterior and simulate new
# datasets (y_rep), then compare y_rep to the observed data.
#
# This is the Julia equivalent of bayesplot::ppc_hist / ppc_dens_overlay in R.
# Here: observed = 50 successes out of 100 trials.

println()
println("=" ^ 60)
println("SECTION 14: Posterior Predictive Checks")
println("=" ^ 60)

try
    using CairoMakie, Distributions, Statistics

    pt_ppc = isdefined(Main, :pt_viz) ? pt_viz :
        pigeons(target = my_target, n_rounds = 10,
                record = [traces; record_default()])

    mat          = sample_array(pt_ppc)
    n_trials     = 100
    n_obs        = 50   # observed successes
    n_post       = size(mat, 1)

    # Simulate y_rep: for each posterior draw (p1, p2), draw one new dataset
    p_post = clamp.(mat[:, 1, 1] .* mat[:, 2, 1], 0.0, 1.0)
    y_rep  = [rand(Binomial(n_trials, p)) for p in p_post]

    frac_cover = mean(y_rep .== n_obs)
    println("\nPosterior predictive mean of y_rep: ",
            round(mean(y_rep); digits=2), "  (observed: ", n_obs, ")")
    println("Fraction of y_rep exactly equal to observed: ",
            round(frac_cover; digits=3))

    # --- 14a: Histogram of y_rep with observed overlay ---
    # A well-calibrated model should have the observed value sitting inside the
    # bulk of the y_rep distribution.
    fig1 = Figure(size = (720, 400))
    ax1  = Axis(fig1[1, 1];
        xlabel = "Simulated successes (y_rep)",
        ylabel = "Frequency",
        title  = "PPC: posterior predictive distribution vs. observed"
    )
    hist!(ax1, y_rep;
        bins     = 40,
        color    = (:steelblue, 0.6),
        strokewidth = 0
    )
    vlines!(ax1, [n_obs]; color = :red, linewidth = 2.5,
            linestyle = :dash, label = "Observed n_obs = $n_obs")
    axislegend(ax1; position = :rt)
    CairoMakie.save("14a_ppc_histogram.svg", fig1)
    println("Saved: 14a_ppc_histogram.svg")

    # --- 14b: ECDF overlay (ppc_ecdf_overlay style) ---
    # Plots a handful of predictive ECDFs against a reference line at observed.
    # Tight clustering around the observed line = good calibration.
    n_lines = 200
    idx     = rand(1:n_post, n_lines)

    fig2 = Figure(size = (720, 400))
    ax2  = Axis(fig2[1, 1];
        xlabel = "Simulated successes",
        ylabel = "Cumulative probability",
        title  = "PPC: predictive ECDF overlay"
    )
    for i in idx
        p_i   = clamp(mat[i, 1, 1] * mat[i, 2, 1], 0.0, 1.0)
        # Binomial CDF at the observed value
        cdf_i = cdf(Binomial(n_trials, p_i), n_obs)
        scatter!(ax2, [n_obs], [cdf_i];
            color      = (:steelblue, 0.07),
            markersize = 6
        )
    end
    # Observed fraction line
    hlines!(ax2, [0.5]; color = :red, linewidth = 1.5,
            linestyle = :dash, label = "0.5 reference")
    CairoMakie.save("14b_ppc_ecdf.svg", fig2)
    println("Saved: 14b_ppc_ecdf.svg")

    # --- 14c: Posterior predictive mean ± SD vs. observed ---
    # A compact numerical PPC summary.
    yrep_mean = mean(y_rep)
    yrep_std  = std(y_rep)
    lo95_ppc  = quantile(y_rep, 0.025)
    hi95_ppc  = quantile(y_rep, 0.975)
    println("\nPredictive 95% interval: [$(lo95_ppc), $(hi95_ppc)]")
    println("Observed ($(n_obs)) is ", (lo95_ppc <= n_obs <= hi95_ppc) ?
            "INSIDE" : "OUTSIDE", " the predictive 95% interval.")

catch e
    println("CairoMakie not available — run: Pkg.add(\"CairoMakie\")")
    println("Error: ", e)
end


println()
println("=" ^ 60)
println("All visualisation sections complete.")
println("Output files saved in the working directory:")
println("  10a_trace_and_density.html   — trace + marginal density")
println("  10b_log_density_trace.html   — log-density trace")
println("  10c_autocorrelation.html     — autocorrelation by lag")
println("  11_pair_plot.svg             — corner/pair plot")
println("  12b_local_barrier.html       — PT local communication barrier")
println("  12c_index_process.html       — replica paths through temp. ladder")
println("  13a_forest_plot.svg          — credible interval forest plot")
println("  13b_halfeye.svg              — half-eye (density + CI)")
println("  13c_density_ridges.svg       — density ridge plot")
println("  14a_ppc_histogram.svg        — posterior predictive histogram")
println("  14b_ppc_ecdf.svg             — posterior predictive ECDF overlay")
println("=" ^ 60)
