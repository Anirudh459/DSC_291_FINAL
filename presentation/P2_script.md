# Person 2 script: The score cut, TPR, FPR and ROC (steps 2 and 3)

Target length: about 4.5 minutes (about 620 words at a normal speaking pace).
Slides: `presentation/P2_slides.pdf` (to present) and `presentation/P2_slides.html` (source; figures load from `../results/step2/` and `../results/step3/`). The same text is in each slide's speaker notes.
Numbers come from `results/step2/summary.json` and `results/step3/summary.json`.

| # | Slide | Time |
|---|---|---|
| 1 | How well does our score cut work? | 0:10 |
| 2 | Keep events with score > 0.5 | 0:40 |
| 3 | Count the peak, subtract the floor under it | 1:05 |
| 4 | Every net 1592 keV event passes | 0:40 |
| 5 | Error bars from a Monte Carlo | 1:25 |
| 6 | Only about 5% of 2103 keV events pass | 0:50 |
| 7 | t = 0.5 sits at the corner of the ROC curve | 0:40 |
| 8 | What the cut gives the rest of the analysis | 0:20 |
| | **Total** | **≈ 5:50** |

---

## 1. Cover (≈ 10 s)

Thanks, [Person 1]. I’m [name]. I’ll cover steps 2 and 3: we choose a score cut, then measure how much signal it keeps and how much background it lets through, using the two peaks you just saw.

## 2. Keep events with score > 0.5 (≈ 40 s)

Our classifier gives every event a score, and we keep events with a score above a threshold. We use 0.5, the default cut in Lecture 3 and homework 2. The lectures give no rule for choosing a different one, so we kept it, and the ROC curve later shows it sits in a good spot.

Then we need two numbers. The true positive rate: how many single-site, signal-like events pass. We measure it on the 1592 keV peak in A, and it becomes the signal efficiency in the fit. And the false positive rate: how many multi-site, background-like events pass, measured on the 2103 keV peak in B. Real data has no labels, so these known peaks are our labels.

## 3. Count the peak, subtract the floor under it (≈ 65 s)

To count a peak, we draw a peak window around it: mu plus or minus two sigma from the step 4 fit, which holds about 95 percent of the peak. On the next slides it’s the orange band. But not every event in that window belongs to the peak. The peak sits on a floor of other events, mostly Compton-scattered gammas, and some of them land inside the window too. So we use the baseline subtraction from Lecture 5.

We count events in a peak window, mu plus or minus two sigma from the step 4 fits, and in two baseline windows, four to six sigma away on each side. Beyond four sigma almost no peak events leak in. We use one window on each side because the floor usually slopes. If it rises to the right, the left window reads too low and the right window too high, by the same amount, so together they give exactly the floor under the peak. With only one side, we’d subtract too little or too much. Together the two baselines are as wide as the peak window, so tau is one.

The efficiency is then: events that pass in the peak minus those that pass in the baseline, divided by the same difference before the cut.

## 4. Every net 1592 keV event passes (≈ 40 s)

Here is the 1592 keV peak in A: blue before the cut, orange after. They almost lie on top of each other.

In the peak window 74 events, and 72 pass. In the baseline windows 9 events, and 7 pass. So the TPR is 72 minus 7 over 74 minus 9: 65 over 65, exactly one. Every net peak event passes.

That doesn’t mean the true efficiency is exactly 100 percent. We only have 65 net events, so we need an honest error bar.

## 5. Error bars from a Monte Carlo (≈ 85 s)

The usual binomial error from Lecture 6 is the square root of epsilon times one minus epsilon, over n. At epsilon equal to one that is zero, which isn’t honest, and it ignores the noise in the baseline.

So we used Monte Carlo error propagation, also from Lecture 6. We can’t repeat the experiment, so we let the computer pretend to. We don’t rerun any models: we take our four counts, the passing and failing events in the peak window and in the baselines, and treat each one as a Poisson count, which a repeat would wobble by about its square root. For the TPR those are 72 passing and 2 failing in the peak window, and 7 and 2 in the baselines. We use passing and failing rather than totals, because the passing events are part of the totals: these four groups don’t overlap, so each can be drawn on its own, and the totals are rebuilt by adding pass and fail. The computer draws 100,000 random sets of four counts with those averages, recomputes the efficiency for each set, and we keep the middle 68 percent of the answers. We use 68 percent because that’s what a plus-or-minus-one-sigma error bar means, so it matches every other error in our analysis. For the TPR that gives 0.97 to 1.03. The range goes above one, which a real efficiency can’t. Here’s why. The baselines are as wide as the peak window, so they tell us how many floor events fail the cut inside the window. The window holds those floor events plus the peak, so it should have at least as many failures as the baselines. Our real data has two and two: no peak events fail, so the TPR is exactly one. In some random redraws, the baselines get more failures than the window, by chance with such small counts, and the formula comes out above one. That’s just noise, not an efficiency above 100 percent.

## 6. Only about 5% of 2103 keV events pass (≈ 50 s)

Now the 2103 keV peak in B. Blue is before the cut, orange after: the peak almost disappears.

Of 133 events in the peak window only 7 pass, and 2 of 25 pass in the baselines. So the FPR is 5 over 108, about 4.6 percent. Its error comes from the same Monte Carlo, this time redrawing 7 passing and 126 failing events in the peak window, and 2 and 23 in the baselines. The spread of the 100,000 FPR values is about 2.8 percent.

We also checked whether the window size matters. With plus or minus 1.5, 2 and 3 sigma, the FPR moves between 3.8 and 4.6 percent. Half that spread is 0.4 percent, much smaller than the statistical error, so we don’t add a systematic.

## 7. t = 0.5 sits at the corner of the ROC curve (≈ 40 s)

Repeating both measurements at every threshold from 0 to 0.99 gives a ROC curve built only from real data peaks, as in Lecture 3 and homework 2. The area under it is 0.98.

Our cut, the red dot, sits right at the corner. The table shows why. Above 0.5 the FPR barely drops, it stays near 4 percent up to 0.9, but the TPR falls, to 77 percent at 0.9. Below 0.5 more background gets in with no gain in signal. So the lecture default is also a sensible choice for our data.

## 8. Hand-off (≈ 20 s)

So here is what I hand on. Step 5 applies the cut, score above 0.5, to all four samples and builds the PDFs. Step 6 uses the TPR, 1.00 plus or minus 0.03, as the signal efficiency. And the cut removes about 95 percent of multi-site background.

Over to [Person 3] for the fit.

---

## Likely questions

- **Why t = 0.5 and not an optimised threshold?** It is the cut used in Lecture3 p. 27 and HW2 Problem 2 Part 2; no lecture gives a rule for choosing another. The ROC table shows higher thresholds lose signal without cutting much more background. Optimising the sensitivity over t (step 8) would go beyond the course.
- **Is the peak window the same as step 4’s fit window?** No. The peak window (μ ± 2σ) is for counting events; step 4’s fit window (±25 keV around each line) was for fitting the Gaussian.
- **How do two baselines cancel a sloped floor?** Example: floor 2 counts/keV under the peak, rising 0.1 per keV. The 12 keV peak window holds 24 floor events. The left baseline (6 keV wide, 15 keV left) holds 0.5 × 6 = 3; the right one 3.5 × 6 = 21. Together 24, exactly right; either one alone, scaled to the peak width, gives 6 or 42. This works for any straight-line floor.
- **Why baselines at 4–6σ?** Beyond 4σ only 0.006% of a Gaussian peak lies outside, so no peak events leak in; staying within 6σ keeps the floor local; one window per side cancels a straight-line slope; 2σ per side gives τ = 1 as in the Lecture5 p. 8 example. Moving the baselines themselves (e.g. 3–5σ) has not been checked.
- **Did you have 100,000 datasets?** No. The data is used once, to get the four counts (72, 2, 7, 2). The computer then draws random numbers: `rng.poisson(72, 100000)` and so on, each scattering around the observed count by about its square root. No model is rerun and the cut isn’t reapplied.
- **Which four counts are redrawn?** The four groups that don’t overlap: peak pass, peak fail, baseline pass, baseline fail. TPR: 72, 2, 7, 2. FPR: 7, 126 (= 133 − 7), 2, 23 (= 25 − 2). Drawing the totals (133, 25) separately from the passing counts would ignore that the passing events are part of them, and could even give more passing than total events. The totals are rebuilt as pass + fail in every draw. The quoted error is the standard deviation of the 100,000 values (TPR 0.032, FPR 0.0275), which matches the middle-68% range.
- **Why the middle 68%?** It’s the convention for a 1σ error bar (68% of a Gaussian lies within ±1σ), so it matches every other error in the analysis and plugs straight into the step 6 fit as the TPR constraint. The middle-68% range also handles a lopsided spread; here it’s nearly symmetric (0.970–1.032; std 0.032). Limits use 90% instead (step 7).
- **How can TPR be above 1 in the error range?** TPR = 1 − [(N − N_c) − (B − B_c)] / (N − B): the bracket is window failures minus baseline failures, i.e. the number of peak events that failed. On average the window has at least as many failures as the baselines (same floor, plus any peak failures), so TPR ≤ 1. Our data has 2 and 2, so TPR = 1. In a Monte Carlo draw like peak 72 pass / 1 fail, baseline 7 pass / 3 fail, TPR = 65/63 = 1.03: noise from small counts, not a physical efficiency.
- **Shouldn’t the baseline fail more than the peak?** As a fraction, yes: 22% of baseline events fail vs 3% in the peak window. But the formula compares counts, and the window contains the same floor events as the baselines plus the peak.
- **Why is the FPR error (0.028) bigger than the binomial one (0.020)?** The Monte Carlo includes the Poisson noise of the baseline counts, which the binomial formula leaves out.
- **Why measure on 1592 / 2103 keV and not on labelled simulation?** Real data has no labels; these peaks are known to be single-site and multi-site (Lecture3 p. 18), so they test the classifier on the actual detector data.
- **Is the 1592 keV peak a perfect stand-in for 2039 keV signal?** It is single-site like the signal but at a lower energy; we assume the score does not depend strongly on energy between 1592 and 2039 keV.
