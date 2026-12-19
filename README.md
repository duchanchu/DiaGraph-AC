# Predicting extubation failure from diaphragm mechanics through compute-adaptive anatomy-aware graph learning

**DiaGraph-AC** studies whether differences in diaphragm motion across regions help predict reintubation within 48 hours of planned extubation. The analysis pairs bedside measurements with ultrasound from both sides of the diaphragm.

## Where the sweep begins

| Sweep | Right hemidiaphragm | Left hemidiaphragm |
| :--- | :--- | :--- |
| Initial four views | Anterior · Lateral | Anterior · Lateral |
| Four additional views | Posterior · Zone of apposition | Posterior · Zone of apposition |

Each region contributes four measurements averaged across three quiet-breathing clips. Thickening fraction describes the relative change in muscle thickness. Excursion measures how far the diaphragm moves. The other two measurements capture thickness at the end of expiration and the speed of thickening during inspiration.

The graph connects regions on the same side and pairs matching regions across sides. The time difference between peak thickening on the right and left is shared across the four bilateral connections. Two graph attention layers combine this timing signal with regional measurements.

## When four views become eight

The first estimate combines the four anterior and lateral views with 14 clinical variables. If its predictive entropy reaches **0.363 nats**, the analysis incorporates the four additional views. The study compares this rule with a fixed eight-view sweep using discrimination, calibration and imaging burden. A separate **10% risk threshold** defines an alert.

## From one development site to three intensive care units

The retrospective cohort includes 2,766 encounters. Site A contributes 971 for training and 243 for internal validation. Sites B and C contribute 902 and 650 for external validation.

Across all three sites, 1,130 of 1,232 eligible encounters received a score. The silent phase recorded scores without displaying them. The visible phase also tracked alert acknowledgements and changes in management.

[Measurement definitions](protocol/measurements.txt) · [Analysis guide](protocol/analysis.txt) · [Published cohort summaries](protocol/published_cohort.json)
