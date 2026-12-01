# Person 1 script: Energy spectra and signal PDF (steps 1 and 4)

Target length: about 4.5 minutes. With the added explanations this version runs about 5:40; trim if needed.
Slides: `presentation/P1_slides.pdf` (to present) and `presentation/P1_slides.html` (source; figures load from `../results/`). The editable deck is at https://claude.ai/artifact/UUhAmxiCFSsQQTRfzJWbAF, and the same text is in each slide's speaker notes.

**Saying "keV":** keV = kilo-electron-volt (1,000 electron-volts), a unit of energy. Say the letters, **"K-E-V"**. The first time (slide 2), say "kilo-electron-volts, or K-E-V".

| # | Slide | Time |
|---|---|---|
| 1 | What a 2039 keV signal looks like in our data | 0:10 |
| 2 | What would a signal look like? | 0:45 |
| 3 | Four samples, four energy spectra | 0:50 |
| 4 | Lines with known energies are our rulers | 0:45 |
| 5 | Each line: a Gaussian on a sloped background | 0:55 |
| 6 | No line at 2039 keV, so we interpolate | 1:00 |
| 7 | The signal shape, with an honest error bar | 0:55 |
| 8 | What the energy work gives the rest of the analysis | 0:20 |
| | **Total** | **≈ 5:40** |

---

## 1. Cover (≈ 10 s)

Hi, I’m [name]. I’ll cover steps 1 and 4 of our analysis: what our energy spectra look like, and what a neutrinoless double-beta decay signal would look like in the energies our regression model predicts.

## 2. What would a signal look like? (≈ 45 s)

Neutrinoless double-beta decay in germanium-76 would send out two electrons that together always carry the same energy, the Q-value: 2039 kilo-electron-volts, or keV. So a signal shows up as one narrow peak at 2039 keV.

Those electrons stop within about a millimetre, so the whole event happens in one spot. We call that a single-site event.

Most backgrounds are gamma rays. They Compton-scatter at several places in the crystal, so they are multi-site, and they are spread out over all energies.

So two things separate signal from background: the score from our classifier, which says single-site or multi-site, and the energy. My part is the energy: what our spectra look like, and exactly where, and how wide, a 2039 keV peak would be in the energies our regression model predicts.

## 3. Four samples, four energy spectra (≈ 50 s)

We combined the score from our classification submission with the energy from our regression submission. The cohort file lists which events belong to each sample, and we used it to split them into four: A and B with 12,000 events each, C with 5,000, and Target with about 3,000.

We checked the energies first: nothing missing or negative, and they agree with the second energy row to about 1 keV.

This figure uses only the energies our regression model predicted; the classifier score isn’t used until the cut in step 2. Each spectrum is scaled to unit area, so each one is a binned PDF. A and B share the same low-energy gamma lines. C is dominated by a broad continuum between 2000 and 2700 keV. Target looks like a mix of the three, and that is exactly what the fit in step 6 uses.

## 4. Lines with known energies are our rulers (≈ 45 s)

To learn how our energy model behaves, we need calibration peaks: lines whose true energy we know from physics. They come from the thorium decay chain, the radioactive source used to calibrate the detector, which is why A, B and C are full of them.

2614 keV, from thallium-208, is the parent line. When that gamma makes an electron–positron pair, the positron annihilates into two 511 keV photons. If one escapes, we see 2103 keV: the single-escape peak, which is multi-site. If both escape, we see 1592 keV: the double-escape peak, which is single-site, just like our signal.

Lecture 3 uses these two as stand-ins for signal and background, and steps 2 and 3 use them to measure the cut efficiencies. The four low-energy lines anchor the bottom of the energy range.

## 5. Each line: a Gaussian on a sloped background (≈ 55 s)

For each line, we take the energies our regression model predicted and histogram only those within 25 keV of the line’s true energy, in 1 keV bins. So the y-axis in every panel is counts per 1 keV bin. Each panel has its own scale, because the lines have very different numbers of events: about a thousand per bin at 239 keV, but only about ten at 1592.

A peak never sits on zero. Underneath it is a floor of other events, mostly gammas that Compton-scattered, and across the window that floor usually tilts a little. So we fit a Gaussian for the peak plus a sloped straight line for the floor. If we forced the floor flat, the Gaussian would shift and widen to make up for it. We use the binned Poisson likelihood from Lecture 10, minimised with iminuit. The 1592 keV line is fit only in A and 2103 keV only in B, matching the project description; the other lines use A, B and C together for more events.

Each fit gives us two numbers: the centre, mu, and the width, sigma.

The biggest peaks have small p-values. With a thousand or more events, small departures from a perfect Gaussian show up, like the narrow spike on top of the 2614 keV peak. I’ll come back to what that means in a moment.

## 6. No line at 2039 keV, so we interpolate (≈ 60 s)

There is no known line at 2039 keV. And we don’t use Target to set the signal shape: Target is where we’re looking for the signal, so using it would be circular. So we interpolate from the lines we do have.

Both panels plot one of the two fit numbers against each line’s true energy. On the left, the y-axis is the fitted centre minus the true energy: how far off our regressor reads. We plot the difference, not mu itself, so that offsets of a fraction of a keV are visible. Our regressor reads slightly low, and more so at higher energy. A straight line fits this well, chi-squared 6 for 5 degrees of freedom. Read at 2039, it says a true 2039 keV event lands at 2038.4 keV.

On the right, the y-axis is the fitted sigma: how wide each peak is, in keV. The widths grow almost in proportion to energy. We also tried the square-root form that is standard for germanium detectors, where the width comes from electronic noise and charge statistics. It fits badly, chi-squared 80 against 14 for the straight line. That tells us most of our spread comes from the neural-network regressor, not from the detector itself. Read at 2039: sigma is 3.9 keV.

## 7. The signal shape, with an honest error bar (≈ 55 s)

So our signal PDF is a Gaussian centred at 2038.4 keV with a sigma of 3.9 keV. Here it is in red on Target’s spectrum near 2039 keV, all scores, no cut. The y-axis is counts per 2 keV bin. The red curve is scaled to 20 example events. That number was chosen only so the curve, about four counts per bin at its top, is about as tall as Target’s background and easy to compare. It is not a measurement, and nothing is fitted here.

One honest caveat. Each calibration fit used a window of plus or minus 25 keV around the line, and that size was a choice. If we refit with windows of plus or minus 15, 25 and 40 keV, the centre barely moves, but the width at 2039 goes from 3.2 to 4.4 keV. That is because of the spike on the 2614 keV peak: a narrow window sees only the spike, a wide one sees the whole body. Half the spread gives a systematic error of 0.58 keV on sigma, about four times the statistical error.

## 8. Hand-off (≈ 20 s)

So here is what I hand on. Steps 2 and 3 get the 1592 and 2103 keV windows, mu plus or minus two sigma from these fits, to measure the true and false positive rates. Steps 5 to 7 get the signal PDF, and will rerun the limit with sigma at 3.3 and 4.5 keV to see whether the width uncertainty matters.

With that, over to [Person 2] for the score cut.

---

## Likely questions (from LOCAL_FINAL_PROJECT_PLAN.md, step 4 Q&A)

- **Why not just use μ = 2039 and the closest peak’s σ?** The regressor reads about 0.6 keV low at 2039, and one peak gives a much bigger error than a line through seven.
- **Why a binned Poisson likelihood, not χ²?** Many bins have 0–5 counts (Lecture10 pp. 2–3).
- **Why are some p-values tiny?** With 1,000+ events, small departures from “Gaussian + line” show up; the window check measures what that does to σ₂₀₃₉.
- **Why linear σ(E), not √?** χ² 13.8 vs 79.6; the spread comes from the regressor, not the detector.
- **Where does the square-root form come from?** It’s the standard resolution model for germanium detectors (noise plus charge-carrier statistics). It isn’t from the course; we tested it because our data is from germanium detectors, and it fits badly.
- **Why leave out 511 keV?** Doppler broadening makes it wider than other lines.
- **Why is 1592 keV signal-like and 2103 keV background-like?** Both 511 keV photons escape at 1592, leaving only the pair’s electron and positron in one spot (single-site); at 2103 one 511 keV photon is absorbed somewhere else (multi-site).
- **Where do the midterm predictions come in?** Every histogram and fit here uses the energies from our regression submission. The fitted μ and σ describe our regressor; the score isn’t used until step 2.
- **Why 20 example events on slide 7?** Only for scale; the real number of signal events is what step 6 measures.
- **Is the “fit window” the same as the window in steps 5–6?** No. Here it is ±25 keV around each calibration line; steps 5–6 fit Target over the full energy range.
- **Was Target ever looked at near 2039 keV?** Slide 7 shows it with no fit, and the signal shape was fixed from the calibration lines only. Target is next plotted near 2039 keV in step 5; the fit isn’t tuned to it.
