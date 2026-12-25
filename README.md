# SWARA

<p align="center">
  <img src="assets/swara-poster.png" alt="SWARA — Make up a word. Teach it to AI." width="540" />
</p>

**Don't learn the AI's language. Let AI learn yours.**

SWARA is an experimental speech AI engine for learning unfamiliar spoken vocabulary from a few human demonstrations and interpreting new combinations of learned words.

Built for the Sarvam Year-End Hackathon 2026 under the Beta Testers track. The prototype is entirely software-based.

## Research question

Can an acoustic learning system recognize newly taught spoken commands and generalize to unseen combinations more reliably than a conventional speech-to-text pipeline with few-shot prompting?

## Proposed experience

1. Record a few examples of an unfamiliar word and assign its meaning.
2. Learn additional words and simple composition rules.
3. Speak a new combination and observe the resulting on-screen action.
4. Correct mistakes and reject commands that the system does not confidently recognize.

For example, teach **Lumo** to mean move right one space and **Veko** to mean twice. Then test the previously unseen command **Veko Lumo**.

## Proposed architecture

- Acoustic features and few-shot spoken-word matching.
- Structured vocabulary memory and compositional command interpretation.
- Sarvam speech recognition for baseline comparisons and teaching instructions.
- Sarvam's latest TTS model for evaluating recognition of synthetic speech after learning from human examples.
- A web-based voice studio with an interactive digital playground.

## Evaluation plan

Compare SWARA against speech-to-text and few-shot prompting baselines on held-out utterances, unfamiliar speakers, unseen command combinations, and unknown commands. Report command accuracy, false acceptance, sample efficiency, and latency. Keep evaluation examples separate from teaching samples.

## Status

- [x] Day 01: Project blueprint and UI concept submitted.
- [ ] Acoustic recognition feasibility experiment.
- [ ] Vocabulary and grammar learning prototype.
- [ ] Sarvam integration and comparative evaluation.
- [ ] Live demo and final submission.

This is a research prototype in development. No benchmark results or working product claims have been established yet.
