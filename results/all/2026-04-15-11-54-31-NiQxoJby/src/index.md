## Pair plot 

Diagonal entries show estimates of the marginal 
densities as well as the (0.16, 0.5, 0.84) 
quantiles (dotted lines). 
Off-diagonal entries show estimates of the pairwise 
densities. 

```@raw html
<img src="pair_plot.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="pair_plot.png"> 🔍 Full page </a>  ⏐<a href="https://sefffal.github.io/PairPlots.jl">🔗 Info </a>
```


## Trace plots 


```@raw html
<img src="trace_plot.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="trace_plot.png"> 🔍 Full page </a>  
```


## Intervals 

Nominal coverage requested: 0.95 
(change via `interval_probability` option which can be passed to `report()`). 

The **credible** interval `(naive_left, naive_right)` is constructed using the quantiles 
of the posterior distribution. It is naive in the sense that it does not take 
into account additional uncertainty brought by the Monte Carlo approximation. 

The radius of a Monte Carlo **confidence interval** with the same nominal coverage, 
constructed on each of the end points of the naive interval is shown in 
`mcci_radius_left` and `mcci_radius_left`. 

Finally, `(fused_left, fused_right)` is obtained by merging the two sources of 
uncertainty: statistical, captured by the credible interval, and computational, 
captured by the confidence intervals on the end points. 

| **parameters** | **naive\_left** | **naive\_right** | **mcci\_radius\_left** | **mcci\_radius\_right** | **fused\_left** | **fused\_right** |
|---------------:|----------------:|-----------------:|-----------------------:|------------------------:|----------------:|-----------------:|
| p1             | 0.453284        | 0.98037          | 0.0141144              | 0.00431883              | 0.43917         | 0.984689         |
| p2             | 0.472864        | 0.985641         | 0.0094256              | 0.00377047              | 0.463438        | 0.989412         |
| log\_density   | -9.88296        | -5.69243         | 0.332713               | 0.011999                | -10.2157        | -5.68043         |
 

```@raw html
<a href="Intervals.csv">💾 CSV</a> ⏐<a href="https://xkcd.com/2110/">🔗 Info </a>
```


## Moments, MCSE, ESS, etc 

The ESS/MCSE/Rhat estimators use `InferenceReports.safe_summarystats(chains)`, which are based on 
the truncated autocorrelation estimator (Geyer, 1992, sec 3.3) computed with FFT 
with *no lag limit*.  
As a result, these estimators should be 
safe to use in the low relative ESS regime, in contrast to the defaults used in MCMCChains, 
[which lead to catastrophic ESS over-estimation in that regime](https://ubc-stat-ml.github.io/ess-bench/report.html).

| **parameters** | **mean** | **std**  | **mcse**   | **ess\_bulk** | **ess\_tail** | **rhat** | **ess\_per\_sec** |
|---------------:|---------:|---------:|-----------:|--------------:|--------------:|---------:|------------------:|
| p1             | 0.715241 | 0.151783 | 0.0067775  | 491.589       | 649.671       | 1.00255  | missing           |
| p2             | 0.7185   | 0.15075  | 0.00671874 | 525.729       | 783.718       | 1.00401  | missing           |
| log\_density   | -6.80671 | 1.1654   | 0.041979   | 724.36        | 823.787       | 1.00634  | missing           |
 

```@raw html
<a href="Moments__MCSE__ESS__etc.csv">💾 CSV</a> 
```


## Cumulative traces 

For each iteration ``i``, shows the running average up to ``i``,
``\frac{1}{i} \sum_{n = 1}^{i} x_n``. 

```@raw html
<img src="cumulative_trace_plot.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="cumulative_trace_plot.png"> 🔍 Full page </a>  
```


## Local communication barrier 

When the global communication barrier is large, many chains may 
be required to obtain tempered restarts.

The local communication barrier can be used to visualize the cause 
of a high global communication barrier. For example, if there is a 
sharp peak close to a reference constructed from the prior, it may 
be useful to switch to a [variational approximation](https://pigeons.run/dev/variational/#variational-pt).

```@raw html
<img src="local_barrier.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="local_barrier.png"> 🔍 Full page </a>  ⏐<a href="https://pigeons.run/dev/output-pt/#Local-communication-barrier">🔗 Info </a>
```


## GCB estimation progress 

Estimate of the Global Communication Barrier (GCB) 
as a function of 
the adaptation round. 

The global communication barrier can be used 
to set the number of chains. 
The theoretical framework of [Syed et al., 2021](https://academic.oup.com/jrsssb/article/84/2/321/7056147)
yields that under simplifying assumptions, it is optimal to set the number of chains 
(the argument `n_chains` in `pigeons()`) to roughly 2Λ.

Last round estimate: ``1.5303850976450049``

```@raw html
<img src="global_barrier_progress.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="global_barrier_progress.png"> 🔍 Full page </a>  ⏐<a href="https://pigeons.run/dev/output-pt/#Global-communication-barrier">🔗 Info </a>
```


## Evidence estimation progress 

Estimate of the log normalization (computed using 
the stepping stone estimator) as a function of 
the adaptation round. 

Last round estimate: ``-5.082685915340117``

```@raw html
<img src="stepping_stone_progress.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="stepping_stone_progress.png"> 🔍 Full page </a>  ⏐<a href="https://pigeons.run/dev/output-normalization/">🔗 Info </a>
```


## Round trips 

Number of tempered restarts  
as a function of 
the adaptation round. 

A tempered restart happens when a sample from the 
reference percolates to the target. When the reference 
supports iid sampling, tempered restarts can enable 
large jumps in the state space.

```@raw html
<img src="n_tempered_restarts_progress.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="n_tempered_restarts_progress.png"> 🔍 Full page </a>  ⏐<a href="https://pigeons.run/dev/output-pt/#Round-trips-and-tempered-restarts">🔗 Info </a>
```


## Swaps plot 


```@raw html
<img src="swaps_plot.png" style="display: block; max-width:100%; max-height:500px; width:auto; height:auto;"/>
<a href="swaps_plot.png"> 🔍 Full page </a>  
```


## Pigeons summary 


| **round** | **n\_scans** | **n\_tempered\_restarts** | **global\_barrier** | **global\_barrier\_variational** | **last\_round\_max\_time** | **last\_round\_max\_allocation** | **stepping\_stone** |
|----------:|-------------:|--------------------------:|--------------------:|---------------------------------:|---------------------------:|---------------------------------:|--------------------:|
| 1         | 2            | 0                         | 3.24135             | missing                          | 0.00462571                 | 1.14827e6                        | -8.14373            |
| 2         | 4            | 0                         | 1.63564             | missing                          | 0.00131225                 | 2.11582e6                        | -5.03948            |
| 3         | 8            | 0                         | 1.16512             | missing                          | 0.00241967                 | 4.13192e6                        | -4.41968            |
| 4         | 16           | 1                         | 1.19939             | missing                          | 0.00445292                 | 8.70541e6                        | -4.03222            |
| 5         | 32           | 6                         | 1.10681             | missing                          | 0.0359573                  | 1.70317e7                        | -4.77374            |
| 6         | 64           | 11                        | 1.35384             | missing                          | 0.0178439                  | 3.41994e7                        | -4.78688            |
| 7         | 128          | 25                        | 1.59749             | missing                          | 0.0357032                  | 6.77612e7                        | -4.97321            |
| 8         | 256          | 43                        | 1.51014             | missing                          | 0.0930262                  | 1.33926e8                        | -4.91818            |
| 9         | 512          | 95                        | 1.47845             | missing                          | 0.166036                   | 2.71653e8                        | -4.93868            |
| 10        | 1024         | 170                       | 1.53039             | missing                          | 0.341798                   | 5.41185e8                        | -5.08269            |
 

```@raw html
<a href="Pigeons_summary.csv">💾 CSV</a> ⏐<a href="https://pigeons.run/dev/output-reports/">🔗 Info </a>
```


## Pigeons inputs 


| **Keys**               | **Values**                                                                                                                                                                                                                                          |
|-----------------------:|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| extended\_traces       | false                                                                                                                                                                                                                                               |
| checked\_round         | 0                                                                                                                                                                                                                                                   |
| extractor              | nothing                                                                                                                                                                                                                                             |
| record                 | Function[Pigeons.traces, Pigeons.round\_trip, Pigeons.log\_sum\_ratio, Pigeons.timing\_extrema, Pigeons.allocation\_extrema]                                                                                                                        |
| multithreaded          | false                                                                                                                                                                                                                                               |
| show\_report           | true                                                                                                                                                                                                                                                |
| n\_chains              | 10                                                                                                                                                                                                                                                  |
| variational            | nothing                                                                                                                                                                                                                                             |
| explorer               | nothing                                                                                                                                                                                                                                             |
| n\_chains\_variational | 0                                                                                                                                                                                                                                                   |
| target                 | TuringLogPotential{...}(Model{typeof(unid\_model), (:n\_trials, :n\_successes), (), (), Tuple{Int64, Int64}, Tuple{}, DefaultContext}(Main.unid\_model, (n\_trials = 100, n\_successes = 50), NamedTuple(), DefaultContext()), DefaultContext(), 2) |
| n\_rounds              | 10                                                                                                                                                                                                                                                  |
| exec\_folder           | nothing                                                                                                                                                                                                                                             |
| reference              | nothing                                                                                                                                                                                                                                             |
| checkpoint             | false                                                                                                                                                                                                                                               |
| seed                   | 1                                                                                                                                                                                                                                                   |
 

```@raw html
<a href="Pigeons_inputs.csv">💾 CSV</a> ⏐<a href="https://pigeons.run/dev/reference/#Pigeons.Inputs">🔗 Info </a>
```

