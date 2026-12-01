# Person 3 script: PDFs after the cut and the fit (steps 5 and 6)

**Status:** step 5 only. Step 6 slides and script will be added once the fit is done.
Slides: `presentation/P3_slides.pdf` (to present) and `presentation/P3_slides.html` (source; the figure loads from `../results/step5/`). The same text is in each slide's speaker notes.
Numbers come from `results/step5/summary.json` (made by `src/step5_apply_cut.py`).

| # | Slide | Time |
|---|---|---|
| 1 | From the cut to the fit | 0:10 |
| 2 | The cut keeps 75% of A, 15% of B and 32% of C | 0:50 |
| | Step 6 slides | to be added |
| | **Total so far** | **≈ 1:00** |

---

## 1. Cover (≈ 10 s)

Thanks, [Person 2]. I’m [name]. I’ll take the cut we just chose, apply it to all four samples, and build the shapes that our fit to Target uses.

## 2. The cut keeps 75% of A, 15% of B and 32% of C (≈ 50 s)

We apply the same cut, score above 0.5, to A, B, C and Target. The top row is the fraction of each sample that passes. A keeps 75 percent, because it is mostly single-site. B keeps only 15 percent, because it is mostly multi-site. C keeps about a third. These are not the TPR and FPR: those were for two peaks, and these are for whole samples at every energy.

On the left are the energy PDFs of the events that pass. A and B share the low-energy lines, and C dominates between 1800 and 2500 keV. So near 2039 keV, the background left after the cut comes mostly from C.

On the right is Target after the cut, with the shape that 10 signal events would make. With 20 keV bins, a signal would show up as a small excess in two bins.

Step 6 fits Target with these shapes. Dividing each sample’s passing counts by its total before the cut builds the pass fraction into the fit, so the fitted thetas count events before the cut.

---

## Likely questions (from LOCAL_FINAL_PROJECT_PLAN.md, step 5 Q&A)

- **Why is A’s pass fraction only 75% when the TPR is 100%?** The TPR is for the 1592 keV peak only. A also has a continuum, and part of it is multi-site.
- **Why 20 keV bins when the signal’s σ is 3.9 keV?** Fewer empty bins, so the fit needs no special handling of zero bins. The cost is that the signal falls in two bins (66% in 2020–2040 keV, 34% in 2040–2060 keV), so its shape isn’t used. Step 6 checks narrower bins.
- **Where does the efficiency correction come in?** Each sample’s passing counts per bin are divided by its events before the cut. That equals pass fraction × PDF, so θ_A, θ_B, θ_C count events before the cut.
- **Do the numbers add up?** With θ_A = 1350 and θ_B = 770, A and B give about 1,130 of Target’s 1,401 passing events, leaving about 270 for C and signal. C at about 906 events would give about 285. Consistent within the calibration uncertainties.
- **Did you look at Target near 2039 keV before fitting?** Yes, in this figure. The fit choices are not tuned to it.
