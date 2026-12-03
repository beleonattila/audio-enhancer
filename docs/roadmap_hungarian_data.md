# Idea: a Hungarian dialogue dataset that makes the pipeline better over time (December 2026)

Status: **step 1 built (December 2026), the rest waiting on the podcasters.** Before starting, find out: their approval (both
hosts' voices would be used for testing and possibly training), the microphone brand and how they set it up,
and which raw files exist.

## Why

The enhancers are generative and trained mostly on English. On Hungarian dialogue they sometimes change words
(docs/candidates.md: *"rossz fiúk"* → *"rossz híjuk"*, *"neki mi jön"* → *"neki milyen"*). The quality scores used so far
(DNSMOS, UTMOS, Distill-MOS) don't use a clean reference, and most were trained on English, so they can't measure this
well. The channel also has episodes recorded with proper microphones: clean Hungarian speech from the same hosts.

## Plan

1. **Word check with review (built: `scripts/wordcheck.py`, Word check page in the panel, `dataset/`).** Whisper transcribes the original and the enhanced
   version with word timestamps. The two are aligned and every span where the words differ is flagged. The flags
   feed the dropout repair (`fixes.json`), and a review view in the panel lets you mark each spot: enhanced is fine
   / revert to original / better with another tool. **Every verdict is saved to a local dataset:** span, both audio
   snippets, both transcripts, why it was flagged, the verdict, and the settings used.
2. **Learn from the verdicts** (after about 5–10 episodes, a few hundred verdicts):
   - a small model that predicts which flagged spans you'll revert, so the obvious cases are handled and you only
     listen to the uncertain ones;
   - repair and mix defaults tuned from the verdicts;
   - the verdicts become a human-judged Hungarian test set for any future enhancer.
3. **Benchmark with a clean reference (needs proper-mic episodes).**
   - Damage a copy of a clean episode to match the bad recordings: low-pass at about 4.5 kHz, plus the room echo,
     noise and AAC compression measured from `raw/szinek.mp4`.
   - Enhance the damaged copy and compare it with the clean original:
     - signal accuracy (PESQ / ESTOI / SI-SDR);
     - word error rate against the clean episode's transcript;
     - speaker similarity, i.e. whether it still sounds like that host.
   - This shows which tool is actually best on these voices.
4. **Cheap extras from the clean episodes:**
   - an EQ target per host, taken from their proper-mic recordings;
   - a voiceprint check that flags spots where the enhancer changes how someone sounds.
5. **Fine-tuning (only if 1–4 aren't enough).**
   - The damaged-copy / clean-original pairs from step 3 are training data for adapting an enhancer to these hosts.
   - Open questions:
     - Is Sidon's training code published? The weights in use are inference-only exports.
     - DialogueSidon2's licence is non-commercial (CC BY-NC).
     - A rented GPU would be needed; 6 GB is not enough.
   - Best data source: one session recorded with the usual setup and close mics at the same time, which gives real
     pairs.

## Questions for the podcasters

- Approval from both hosts to use their voices for testing and training. The data stays local.
- Microphone brand and model, and how the recordings are set up. How do the bad recordings differ from the good ones?
- Raw files: separate tracks per host, or only the final mix? WAV/FLAC or compressed? How processed is the published
  audio (music, compression, noise gate, EQ)?
- About how many hours of proper-mic material exist?
- Would they record one session with both setups at once?
