---
title: "IoTWatt, year two"
date: 2026-12-09
description: "Mirza Hidayat on his second year leading engineering for IoTWatt at Saturn Pyro: why 'done' became the bottleneck, what ML research taught him about data, and why he built an AI software factory."
tags:
  - writing
  - iotwatt
  - engineering-leadership
  - tooling
series: Building IoTWatt
publish: true
---

> _follow-up to [[It's been more than a year]]. another year in, and the lessons changed shape._

Last time I wrote about IoTWatt (November 2025) the lesson was about me: stop the what-ifs, put the head down and build. I'd say I did that. The product grew, the team grew, and a lot more of my week became deciding things rather than writing them.

So this year's lessons are less about soft skills and more about *systems*. Where the work actually gets stuck, what the data is actually telling us, and how one tech lead stops being the ceiling of a team.

### 1. "Done" was the bottleneck, and it was me

At the end of the year I pulled six months of our issue history and looked at it properly instead of by feel. The thing I expected to find was slow developers. That's not what it said.

Developers were mostly handing work off on time. What wasn't on time was the step *after* hand-off: acceptance. Only I moved issues to Done, and the queue of finished-but-not-accepted work had a long, ugly tail. Some of it had been sitting for weeks.

That changes how you plan:
- **Give developers hand-off dates, and put the acceptance buffer on the phase.** Judging people at Done was judging them for my queue.
- **Short projects run about three times over their estimate; long ones barely run over at all.** Small things get eaten by context switching and review drain. Plan for that instead of being surprised every sprint.
- **Not everything needs me.** The proposal now is peer review plus CI to merge, with me only accepting the risky classes: calculations, tenancy and auth, schema changes, anything touching production, and audit fixes. Plus WIP limits, because twenty things "in progress" is zero things in progress.

Last year I wrote *context beats complexity*. This year it's *measure the queue before you blame the people in it*.

### 2. Labels by design

This year we finally did real AI and ML research on our own data: anonymised, across sites and months of readings, with proper research rounds instead of one-off notebooks.

The models weren't the interesting part. The data structure was.
- **Most meters didn't have a specific equipment class.** The labels we did have were correct, just sparse.
- **A meaningful chunk of the "this meter feeds that one" relationships didn't match what the readings said.**
- **Support tickets aren't fault labels.** None of the incidents we checked were things the data had flagged beforehand. A ticket tells you someone complained, not what broke.
- **Baselines are great at the site supply and much worse on a single machine.** A whole building is predictable; one machine isn't.

So the conclusion wasn't "we need a better model". It was: every module we build from now on collects the labels it'll need later, by design. If a user confirms what a machine is, or marks that a measure was implemented, that's a training label. Throwing it away is throwing away the next model.

It ties back to last year's *attribution is everything*: you can't attribute savings to "Chiller 2" if the system isn't sure which meter Chiller 2 is.

### 3. Scaling myself: the software factory

The honest problem with being the only person who can close things is that the team's speed is capped at mine. Hiring helps. So does making sure my time goes to the decisions only I can make.

So this year I built what I call a **software factory**: an always-on machine that takes a well-scoped issue, labelled for it, and turns it into a reviewed pull request.
- It **reads the codebase through a knowledge graph** first, so it starts with context instead of guessing.
- It **designs before it builds** for anything that smells like a schema change, a calculation or a new endpoint, and waits for my approval.
- It **writes tests first, verifies, reviews its own work**, then opens a PR. It never merges. A human always does.
- **Everything that needs me lands in one inbox**: approve this design, retry or abandon that run, post this review. I can answer it from my phone, my laptop or the issue tracker.
- It **runs sandboxed**, with no cloud credentials and only the access it needs. It's boring on purpose.

As of writing it's fully installed and waiting on its first real dry run. The point isn't to replace the team. It's to clear the small, well-defined work so the team and I spend our time on the hard parts. I wrote up the whole setup in [[The Intelligence System]].

### What's next

- **Energy audits as a product**: guided audit workflows with measures that move from proposed to completed to verified, with savings attributed along the way.
- **A platform-wide equipment register**, so every efficiency calculation knows what it's looking at (and collects labels while it's at it).
- **Turning the factory on for real** and seeing whether it earns its keep.

And somewhere in between, a physics master's. That's its own post.

---

_I'm the technical lead for [IoTWatt](https://iotwatt.io) at Saturn Pyro Sdn. Bhd. More about me: [[about|About Mirza Hidayat]]._
