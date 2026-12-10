---
title: The Learning Space
date: 2026-12-09
description: "How Mirza Hidayat studies for his physics master's at ITB: a learning-harness workspace with source notes, worked derivations, tutoring sessions and a knowledge graph."
tags:
  - project
  - physics
  - learning
  - tooling
publish: true
---

> _a physics master's after a computer science degree means a lot of catching up. this is how i do it._

I came into the Magister Fisika at ITB from computer science. The courses (electrodynamics, analytical mechanics, theoretical physics, electronic materials) assume years of physics I mostly taught myself. So I built a workspace that makes catching up systematic instead of panicked.

It's built on LearnHarness. The public version is on GitHub: **[ybmirz/learning-space-public](https://github.com/ybmirz/learning-space-public)**, with the knowledge graph (about 4,600 concepts and 1,800 derivation chains) and the reading list. My full working copy stays private, because it holds textbooks, lecturer material, exam papers and graded work that aren't mine to share.

### What's in it

- **`library/`**: source material by course. Handouts, papers and lecture notes as PDF, LaTeX and Markdown.
- **`notes/`**: my own notes, written in a notebook plugin that keeps version history.
- **`chats/`**: teaching and practice sessions with an AI tutor, kept so I can see how my understanding changed.
- **`graph/`**: a knowledge graph linking concepts across courses. Gauss's law in electrodynamics and the divergence theorem in mechanics are the same idea wearing different clothes.
- **A few small plugins I wrote** (all open source, MIT):
  - [notes reader](https://github.com/ybmirz/learnharness-notes-reader)
  - [notebook with version history](https://github.com/ybmirz/learnharness-notebook)
  - [sync](https://github.com/ybmirz/learnharness-harness-sync), which commits and pushes so the space follows me between machines
  - [teach-then-practice](https://github.com/ybmirz/learnharness-teach-then-practice)

### How I use it

1. **See every step derived.** No "it can be shown that". If a lecture skips three lines, the space fills them in.
2. **Re-do it closed-book.** A derivation doesn't count until I can write it from a blank page.
3. **Drill the exam style.** ITB exams are worked problems (*soal*), so I practise those, in Indonesian, the way the lecturer writes them.
4. **Predict the questions.** For each topic, what would the lecturer ask, and what's the trap?

For my thesis topic, photonic quantum computing, I use a Socratic tutor that asks rather than lectures. It checks my derivations with small numerical tests and keeps a learning plan and log up to date.

Some of what comes out of this gets published here: lecture notes, worked answers, and the [[Electronic Materials FI5131 Class Work|FI5131 shared book on thin-film deposition]] I put together with my class.

How it fits with everything else: [[The Intelligence System]].
