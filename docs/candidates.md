# Candidate tools for Hungarian dialogue: comparison (December 2026)

Every candidate from the December 2026 research list, run on the same two excerpts of a real Hungarian episode
(`raw/szinek.mp4`, two speakers, 185 kbps AAC; its speech content stops at about 4.5 kHz) next to the tools the
pipeline already uses. RTX 4050 Laptop GPU (6 GB), one model on the GPU at a time.

- **A_general**: 3 min from 10:00, about 2% overlapping speech.
- **B_overlap**: 60 s from 52:01, the stretch with the most overlap outside the outro (29% of frames with both voices,
  found by running DialogueSidon2 on the whole file and checking where both speaker tracks are active).

Reproduce: `./setup.sh --all`, `./experiments/setup_candidates.sh`, cut excerpts into `work/candidates/input/`, then
`./experiments/compare_candidates.sh` and `.venv/bin/python eval/listen_page.py` (a local page with every output,
the scores, the transcripts and a blind mode: `work/candidates/out/index.html`).

## Metrics

`eval/compare.py`. DNSMOS (SIG/BAK/OVRL, P808), UTMOS22 (trained on English/Japanese: a rough guide here),
**Distill-MOS** (DMOS, XLS-R based, multilingual), effective bandwidth, pause noise floor, and a Hungarian content
check with Whisper large-v3-turbo: `conf` = mean token log-probability, `drift` = character error rate of the
system's transcript against the original's transcript. Drift is not an accuracy score (the original's transcript has
errors, and enhanced versions often reveal backchannels the original transcript missed), so the transcripts in
`work/candidates/out/<excerpt>/transcripts/` were also read side by side.

## Results

**A_general (3 min)**

| system | OVRL | DMOS | UTMOS | bw (Hz) | floor (dB) | conf | drift % | compute s / audio min | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| original | 2.07 | 3.19 | 1.27 | 5637 | -32.7 | -0.12 | 0 | | |
| Sidon (current) | **3.48** | 4.50 | **2.85** | 8824 | -48.6 | -0.07 | 10.2 | 2.8 | 2.2 |
| Sidon → DFN (current README chain) | **3.48** | 4.51 | **2.86** | **8848** | -52.6 | -0.07 | 10.2 | 3.2 | 2.2 |
| Separate + Sidon (panel default until December 2026) | 3.39 | 4.31 | 2.59 | 8648 | -52.2 | -0.08 | 8.4 | 21 | 2.2 |
| ClearerVoice SE (current) | 2.27 | 3.30 | 1.28 | 5637 | -52.8 | -0.12 | 2.9 | 1.9 | |
| **DialogueSidon2** | 3.47 | 4.31 | 2.61 | 5777 | **-59.1** | **-0.06** | 9.2 | 5.1 | 3.4 |
| DialogueSidon2 → Sidon per voice | 3.44 | 4.27 | 2.62 | 8660 | -48.0 | -0.07 | 8.6 | 10.7 | 3.4 |
| **DialogueSidon2 → LavaSR** | **3.48** | 4.46 | 2.60 | 6902 | -55.2 | -0.07 | 9.5 | 5.5 | 3.4 |
| LavaSR v2 (bandwidth only) | 2.07 | 3.18 | 1.28 | 7605 | -32.3 | -0.15 | 4.8 | 0.4 | 0.2 |
| LavaSR v2 + denoise | 2.40 | 3.13 | 1.29 | 7746 | -43.4 | -0.14 | 5.2 | 0.4 | 0.2 |
| TF-Restormer | 2.98 | **4.59** | 2.50 | 7078 | -40.8 | -0.11 | 8.3 | 23 | 1.0 |
| UniPASE | 3.28 | 4.09 | 2.19 | 6691 | -49.1 | -0.13 | 10.8 | 5.9 | 3.3 |
| Apollo | 2.06 | 3.17 | 1.27 | 5297 | -32.8 | -0.12 | 2.1 | 11 | |
| Stream.FM de-reverb (16 kHz) | 2.81 | 3.60 | 1.85 | 5766 | -46.7 | -0.10 | 6.8 | 23 | 2.5 |
| Stream.FM enhancement (16 kHz) | 1.71 | 1.45 | 1.31 | 4781 | -59.2 | -1.01 | 94.1 | 27 | 2.6 |

**B_overlap (60 s)**

| system | OVRL | DMOS | UTMOS | bw (Hz) | floor (dB) | conf | drift % |
|---|---|---|---|---|---|---|---|
| original | 1.65 | 2.93 | 1.26 | 5344 | -35.7 | -0.28 | 0 |
| Sidon | **3.45** | 4.41 | 2.34 | 10078 | -45.7 | -0.17 | 16.6 |
| Sidon → DFN | **3.45** | 4.45 | **2.42** | **10102** | -50.7 | **-0.16** | 17.2 |
| Separate + Sidon | 3.06 | 3.45 | 1.83 | 9176 | -48.6 | -0.23 | 12.2 |
| DialogueSidon2 | 3.00 | 3.33 | 1.70 | 6574 | **-56.1** | -0.18 | 21.2 |
| DialogueSidon2 → Sidon per voice | 3.09 | 3.46 | 1.72 | 9152 | -47.1 | -0.23 | 18.9 |
| DialogueSidon2 → LavaSR | 2.99 | 3.44 | 1.68 | 5930 | -54.9 | -0.19 | 18.6 |
| LavaSR v2 + denoise | 2.41 | 2.93 | 1.27 | 5941 | -44.4 | -0.28 | 15.6 |
| TF-Restormer | 2.93 | **4.47** | 2.19 | 7008 | -41.9 | -0.40 | 30.1 |
| UniPASE | 2.90 | 3.60 | 1.66 | 8250 | -45.3 | -0.29 | 19.4 |
| Stream.FM de-reverb | 2.50 | 2.96 | 1.41 | 5648 | -47.4 | -0.23 | 19.1 |
| Stream.FM enhancement | 1.70 | 1.42 | 1.30 | 4125 | -60.6 | -0.82 | 96.8 |
| Apollo / LavaSR only / ClearerVoice SE | 1.65–1.85 | 2.87–3.02 | 1.25–1.27 | | | | |

## What the transcripts show

- **Sidon and DialogueSidon2 keep the words** on the general excerpt; their transcripts read as clean Hungarian.
  DialogueSidon2 → LavaSR even gets *felismerd* right where the original's transcript has *felismer*.
- **UniPASE and TF-Restormer change Hungarian sounds**, the generative-hallucination risk the research flagged for
  models built on English-centred speech representations: UniPASE *talhuzom*, *agributumaim*, *rükk*, *arré ó*;
  TF-Restormer *fel ennoboljunk a napributumaim*, *viszlábbá ledél*, and on B a repeated *hogy ilyen… megőrő, sebb*.
  TF-Restormer's top Distill-MOS is therefore misleading: it sounds clean and says the wrong thing.
- **On the overlap excerpt every enhancer reveals the second speaker's backchannel** (*igen, igen, igen*) that the
  original's transcript misses (that is part of their higher drift). The phrase *a rossz fiúk között mindig ő az, aki
  mindenkit leterít* comes out as *rossz síjuk / rosszíjuk* (Sidon, Separate + Sidon), *rossz híjuk … mindenkit
  leterít* (DialogueSidon2), *rossz fiúk* (UniPASE). *neki mi jön természetesen* becomes *neki milyen természetesen*
  in all four Sidon-family outputs and survives only in UniPASE: listen to that spot.
- **Stream.FM enhancement** destroys this speech (Whisper hears nothing). The repository's own CLI with the official
  checkpoint gives the same result, so it is the model (trained on studio English + noise), not the runner.

## Verdict

| Candidate | Verdict |
|---|---|
| DialogueSidon2 | **Keep, decide by ear.** Ties Sidon on the general excerpt with the quietest pauses and the best ASR confidence; scores lower than Sidon on the overlap excerpt, but the metrics reward single-voice cleanliness, not how overlaps sound. Pair with LavaSR (cleaner pauses) or Sidon per voice (more bandwidth). |
| LavaSR v2 | **Keep as the partner of DialogueSidon2** (+0.15 DMOS, keeps the quiet pauses, 1 s for 3 min). Useless alone on this material: it extends whatever band it gets, and here the band ends at 4.5 kHz. Set `--cutoff` to where the real content ends. |
| TF-Restormer | Reject for Hungarian: invents words. |
| UniPASE | Reject for Hungarian: changes phonemes on ordinary speech. |
| Apollo | No effect: a music model for low-bitrate MP3, and this source is 185 kbps AAC. Retest only on the 68 kbps MP3 episodes. |
| Stream.FM | Reject: enhancement fails out of domain; de-reverb is mild, 16 kHz only. |
| Distill-MOS | Keep in `eval/compare.py`. |

## Outcome

- **LavaSR is in the control panel**: as its own step (`LavaSR`, `scripts/lavasr_enhance.py`, envs/lavasr in
  `./setup.sh --all`) and as the `LavaSR` bandwidth option of the DialogueSidon2 step.
- **Cutoff.** After DialogueSidon2, 6 kHz scored best on both excerpts, so the DialogueSidon2 option uses it:

  | cutoff (Hz) | 4500 | 5000 | 5500 | 6000 | 7000 | 8000 |
  |---|---|---|---|---|---|---|
  | DMOS, A_general | 4.45 | 4.44 | 4.44 | **4.46** | 4.35 | 4.34 |
  | DMOS, B_overlap | 3.36 | 3.40 | 3.33 | **3.44** | 3.26 | |

  The standalone step's `auto` cutoff looks for the sharp drop a codec low-pass or a phone line leaves in the
  long-term spectrum (at least 12 dB within about 500 Hz) and goes just below it. On A_general's original it finds
  3950 Hz. With no sharp drop it uses 6 kHz. B_overlap's original has a softer drop (about 9 dB), the same size as
  natural speech roll-off, so it gets 6 kHz.
- **Removed:** the TF-Restormer, Stream.FM and UniPASE environments, weights and repo clones (about 20 GB). Their
  runners stay in `experiments/candidate_run.py`, and `./experiments/setup_candidates.sh tfrestormer streamfm unipase`
  rebuilds them at the tested commits. Their outputs and scores stay in `work/candidates/out/`.
- **Apollo** stays installed (52 MB) until it has been tried on the 68 kbps MP3 episodes.

The scores cannot settle the main question (does DialogueSidon2 make overlapping Hungarian dialogue sound better than
Sidon?). Listen to B_overlap in the listening page, in blind mode first.
