# Person 3 script: PDFs after the cut and the fit (steps 5 and 6)

Presenter: Jaisurya Sundarbabu.
Slides: `presentation/P3_slides.pdf` (to present) and `presentation/P3_slides.html` (source; figures load from `../results/step5/` and `../results/step6/`). The same text is in each slide's speaker notes.
Numbers come from `results/step5/summary.json` (`src/step5_apply_cut.py`), `results/step6/summary.json` (`src/step6_fit.py`) and `results/step6/robustness.json` (`src/step6_robustness.py`). The slide panels are cut from `step6_fit.png` by `presentation/make_p3_figures.py`.

| # | Slide | Time |
|---|---|---|
| 1 | From the cut to the fit | 0:10 |
| 2 | The cut keeps 75% of A, 15% of B and 32% of C | 0:50 |
| 3 | Target after the cut = A + B + C + signal | 0:50 |
| 4 | The fit describes Target across the spectrum | 0:45 |
| 5 | θ_NLDBD = 4.9 +4.3 / −3.6 events, 1.4σ from zero | 1:00 |
| 6 | Fit choices move θ_NLDBD far less than its error, and hand-off | 1:05 |
| | **Total** | **≈ 4:40** |

---

## 1. Cover (≈ 10 s)

Thanks, [Person 2]. I’m Jaisurya. I’ll take the cut we just chose, apply it to all four samples, build the shapes for our fit, and then fit Target to find how many signal events it holds.

## 2. The cut keeps 75% of A, 15% of B and 32% of C (≈ 50 s)

We apply the same cut, score above 0.5, to A, B, C and Target. The top row is the fraction of each sample that passes. A keeps 75 percent, because it is mostly single-site. B keeps only 15 percent, because it is mostly multi-site. C keeps about a third. These are not the TPR and FPR: those were for two peaks, and these are for whole samples at every energy.

On the left are the energy PDFs of the events that pass. A and B share the low-energy lines, and C dominates between 1800 and 2500 keV. So near 2039 keV, the background left after the cut comes mostly from C.

On the right is Target after the cut, with the shape that 10 signal events would make. With 20 keV bins, a signal would show up as a small excess in two bins.

Step 6 fits Target with these shapes. Dividing each sample’s passing counts by its total before the cut builds the pass fraction into the fit, so the fitted thetas count events before the cut.

## 3. Target after the cut = A + B + C + signal (≈ 50 s)

Step 6 asks: how much of each ingredient is in Target? We model the expected number of Target events in every energy bin as A plus B plus C plus a signal, each scaled by a theta.

The key detail is how we scale. For each sample we take the number of its events that pass the cut in that bin, and divide by ALL its events, passing or not. That ratio is the pass fraction times the PDF. So the thetas we fit are counts BEFORE the cut, which is what the project asks for, and the cut efficiency is built in automatically. The signal is the Gaussian from step 4, and it passes the cut at the TPR from step 2.

We fit by maximum likelihood: in each 20 keV bin the observed count is Poisson around the expectation.

We don't fit blind. The project gives calibration estimates for theta A and theta B, and step 2 measured the TPR, so those enter as Gaussian constraints: the fit can move them, but pays a penalty for straying outside their errors. Theta C and the signal are free; the signal is required to be zero or more.

## 4. The fit describes Target across the spectrum (≈ 45 s)

Here is the best fit. Black points are Target after the cut, red is the total model, and the coloured lines are the components. On the left, the full range: A, in blue, carries the low-energy lines; C, in orange, carries the shoulder from 1800 to 2500 keV; B, in green, is small because the cut removed most of it.

On the right is the region around 2039 keV. The purple bump at 2039 is the fitted signal: a handful of events in two bins.

Two checks that the fit is sensible. The fitted components add up to 1,404 events after the cut, against 1,401 observed. And the goodness of fit: we drew 300 pseudo-datasets from the best fit, refitted each, and compared their Poisson deviance to ours. Ours sits in the middle, p = 0.62. We used pseudo-datasets because many bins hold only a few events, so a chi-squared table would not be valid.

## 5. θ_NLDBD = 4.9 +4.3 / −3.6 events, 1.4σ from zero (≈ 60 s)

This is the number step 6 is about. The best fit is 4.9 signal events before the cut. Because the TPR is 1, that's also 4.9 after the cut.

To get its uncertainty we use the profile likelihood, on the left. For each possible value of theta NLDBD we refit all the other parameters, and plot how much worse the fit gets. Where the curve rises by 1, that's the 68% interval: 1.3 to 9.2 events. At zero signal the curve is at 2, so zero is 1.4 sigma away: not significant. That's why step 7 sets an upper limit rather than claiming a discovery.

On the right are all four thetas. Theta A and theta B land right on their calibration estimates, and theta C comes out at about 920. Their errors come from the Bayesian posterior, which we sampled with MCMC. The posterior mean for the signal is a bit higher, 6.5, because it's cut off at zero and skewed, so we quote the best fit.

## 6. Fit choices move θ_NLDBD far less than its error (≈ 65 s, including the hand-off)

Any fit involves choices, so we redid it twelve more ways, changing one choice at a time. Each row is the best fit and its 68% interval; the blue band is our nominal interval.

The biggest effect is binning. Our 20 keV bins put the signal into only two bins, so we tried 5, 10 and 40 keV bins, and shifted the bin edges. The result moves between about 3 and 5.6, a spread of 0.9 events. We quote that as a systematic.

We also tested things the nominal fit ignores. The A, B and C templates come from a limited number of events, so we added a Barlow–Beeston term for their statistical noise. We fitted the events that fail the cut together with those that pass. We moved the signal width by one sigma, and we dropped the calibration constraints. None of these moves the answer by more than half an event.

Everything stays well inside the statistical error of about 4 events, so the result is driven by the data near 2039 keV, not by our choices.

So step 6 gives 4.9 signal events, plus 4.3 or minus 3.6 statistical, plus or minus 0.9 from binning. That's only 1.4 sigma from zero, so step 7 uses this same likelihood to set a 90% upper limit, and step 8 works out our sensitivity. Over to Abishek.

---

## Likely questions: step 5

- **Why is A’s pass fraction only 75% when the TPR is 100%?** The TPR is for the 1592 keV peak only. A also has a continuum, and part of it is multi-site.
- **Why 20 keV bins when the signal’s σ is 3.9 keV?** Fewer empty bins, so the fit needs no special handling of zero bins. The cost is that the signal falls in two bins (66% in 2020–2040 keV, 34% in 2040–2060 keV), so its shape isn’t used. The robustness slide shows narrower bins give a consistent answer.
- **Where does the efficiency correction come in?** Each sample’s passing counts per bin are divided by its events before the cut. That equals pass fraction × PDF, so θ_A, θ_B, θ_C count events before the cut.
- **Do the numbers add up?** After the fit, A, B, C and signal predict 999 + 110 + 290 + 4.9 = 1,404 passing events, against 1,401 observed.
- **Did you look at Target near 2039 keV before fitting?** Yes, in this figure. The fit choices are not tuned to it, and the robustness study shows the answer doesn’t depend on them.

## Likely questions: step 6

- **Why a binned Poisson likelihood and not chi-squared?** Many bins hold 0–5 events. Chi-squared assumes Gaussian errors, which fail at low counts and give biased fits; the Poisson likelihood is exact for counts.
- **What does "profile likelihood" mean?** For each fixed value of θ_NLDBD, refit every other parameter to its best value, and record how much the likelihood drops. The curve of −2 Δln L against θ_NLDBD gives the interval: it rises by 1 at the 68% edges.
- **Why are θ_A and θ_B constrained but θ_C free?** The project gives calibration estimates for A and B only. With no outside information on C, the data alone must determine it, mainly from the 1800–2500 keV shoulder.
- **Why is θ_NLDBD forced to be ≥ 0?** A negative number of events is unphysical. The cost is that the interval is clipped at zero when the best fit is near zero; here it isn’t, since the interval starts at 1.3.
- **Is 4.9 events a discovery?** No. Zero signal is only 1.4σ away (−2 Δln L = 2.0). That is why step 7 sets an upper limit.
- **Why does the Bayesian posterior give 6.5 while the best fit is 4.9?** The posterior is cut off at zero and has a long tail to high values, so its mean sits above its peak. The best fit is the peak of the likelihood.
- **How do you know the fit is good?** The fitted totals match (1,404 vs 1,401), and the goodness-of-fit p-value from 300 pseudo-datasets is 0.62.
- **What is Barlow–Beeston?** The A/B/C templates are histograms of a finite number of events, so each bin has its own Poisson noise. Barlow–Beeston-lite gives each bin a small scale factor, constrained by that noise, and solves for it analytically. At 20 keV it changes θ_NLDBD by only 0.1, because 20 keV bins hold enough template events.
- **Why fit the failing events as well?** They contain almost no signal but many background events, so they pin down θ_B and θ_C with all 3,026 Target events. θ_C moves from 920 to 861; θ_NLDBD moves by 0.5.
- **What is your systematic uncertainty?** ±0.9 events: the spread of θ_NLDBD when we change bin width (5–40 keV) and shift bin edges. Signal width ±1σ, template statistics, fitting failing events and dropping the A/B constraints each move it by at most 0.5.
- **Why does the 5 keV fit give a smaller value (3.3)?** With narrower bins the fit uses the shape of the peak. The passing Target events near 2039 keV sit at 2030–2037 and 2044–2045 keV, with none between 2037 and 2043, right where a Gaussian centred at 2038.4 keV would put most of its events. 20 keV bins can't see that gap; 5 keV bins can. That is inside the ±3.9 statistical error, and it is why we quote the binning spread as a systematic.
