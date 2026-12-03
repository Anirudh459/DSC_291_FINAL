# P4 — Steps 7 and 8

## Step 7: observed upper limit
Starting from the Step 6 fit, our estimated pre-cut signal yield is 4.88 events. We fix the signal yield at successive nonnegative values and refit the background yields and TPR. The profile statistic is twice the difference between the constrained and global minimum negative log likelihoods. For a one-sided asymptotic 90% limit, the threshold is 1.6424. The upper crossing is 10.50 events. This is not a statement that there is a 90% probability the true yield is below this value.

## Step 8: experimental sensitivity
We set the signal yield to zero and refit the background parameters. We generate 300 independent Poisson histograms from that background-only expectation, refit each, and compute the same 90% upper limit. The median is 4.68 pre-cut events, with a central 68% band of 2.38–9.10. The observed limit is higher than the expected median because the observed data favor a positive signal yield. The Step 6 significance is about 1.42 sigma, so this is not discovery evidence.

## Limitations and Q&A
- Why profile? To account for uncertainty in the background yields and TPR when testing each signal strength.
- Why median? It describes the typical upper limit expected without signal, and is less affected by long tails than the mean.
- Why 1.642? It is the squared 90th percentile of a standard normal for a one-sided asymptotic test. Other interval constructions have different thresholds.
- Are the limits exact? No. Sparse bins and the nonnegative boundary may affect coverage. The simulations estimate conditional sensitivity, not demonstrate 90% coverage. The templates, signal calibration and auxiliary measurements are held fixed when generating toys. The uncertainty constraints remain in each fit.
