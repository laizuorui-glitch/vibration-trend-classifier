# Vibration Trend Classification and Onset Estimation

Entry for make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13 stdlib only) reads one JSON line per `.in` file from
`MAKEFUN_INPUT_DIR` and writes `{"label", "onset_time"}` per `.out` file to
`MAKEFUN_OUTPUT_DIR`.

Method: median-based, log space. Floor filter removes inactive low
readings; glitch filter ignores isolated spikes for level estimation;
rules A/B/C for `insufficient_data`; first sustained departure from the
early baseline, refined by a jump-only change-point fit (and, for a
gradual rise, by the change-point gain); shape classified from the
post-onset level as `sustained_rise`, `step_stable`, or `spike_recovery`.

Local dev score: 8/8 on the kit's public examples.
