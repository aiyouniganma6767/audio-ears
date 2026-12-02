# Changelog

## 1.4.0 — 2026-12-02

- **~2x faster, same numbers** (25/25 self-tests still pass; peak frequencies move by
  <0.001 %, level/intensity by <1 %):
  - key estimation: the per-frame Python loop over 2048 bins became one `bincount`;
    2.45 s → 0.15 s on a 115 s file.
  - window (`_hann`) and frequency axis (`_freqs`) cached by size — recomputed
    thousands of times before.
  - `spectrum_peaks` zero-padding 4x → 2x, `estimate_f0` 8x → 4x; the parabolic
    interpolation was already doing the work.
  - short files (< one analysis window) are zero-padded instead of crashing.
- Measured on this phone: 115 s file 6.3 s → 3.0 s; 220 s file 11.1 s → 5.8 s.
- `examples/sample-report.md` is still the 1.3.0 render (its numbers are within the
  deltas above).

## 1.3.0 — 2026-11-26

- **Voices are amplitude-filtered**: a candidate quieter than 14 dB below the main note is
  treated as a previous strike's tail / reverb and not reported as a parallel voice.
  JSON voice entries now carry `rel_db`; result on real material: 安心-v2 29 → 19,
  鲸屿集-白天 86 → 65, 碑-v2 34 → 24 reported parallel voices, chords unaffected.
- Self-test: new "tail is not a voice" case (25 total).

## 1.2.1 — 2026-11-26

- Report wording: "parallel voices" is described as *other fundamentals still ringing inside the
  analysis window (including the previous strike's tail)*, not as a transcription of a chord.

## 1.2.0 — 2026-11-26

- **Tempo**: onset-flux autocorrelation is now comb-scored over lag × 2/3/4, with parabolic
  refinement. Fixes legato material being locked to the wrong metrical level (a 120 BPM
  arpeggio with overlapping bells used to report 200 BPM; now 119).
- `--version` / `--help` covered by tests; self-test grew to 24 cases.

## 1.1.0 — 2026-11-26

- **`--json`**: structured output on stdout (`basic`, `events`, `timeline`, `masking`,
  `sections`, `roughness_hotspots`, `brightness`, `paths`, …), Markdown report still written.
- **Simultaneous voices** (model, up to 3): integer-supported candidates that form a common
  interval; octave/harmonic and inharmonic-partial candidates are filtered out.
- `--no-spectrogram`, `--version`.
- Fix: lossy codes (mp3/aac) smeared the attack over a few frames and the same-frame level
  gate silently dropped **every** onset in such files — level gate now looks 3 frames ahead.
- Fix: a clean single-partial tone was rejected as "not tonal" (added a spectral-concentration gate).
- Fix: onset threshold used p99, so one loud attack raised the bar and hid quieter strikes (now p90).
- Fix: all-silent files reported key confidence `-9.00` and guessed a tempo; both now report "unknown".
- Self-test grew from 12 to 21 cases (chords, JSON, 24-bit WAV, clipping, silence, echo negatives).

## 1.0.0 — 2026-11-25

- First release: pitch/cents, Sethares roughness, critical-band beating, masking hints,
  silence + spectral-novelty segmentation, key and tempo estimates, spectrogram,
  echo de-duplication, quiet-gate, 12 self-tests.
