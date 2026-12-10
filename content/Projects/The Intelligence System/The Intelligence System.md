---
title: The Intelligence System
date: 2026-12-09
description: "How Mirza Hidayat runs his work and study with AI: a voice assistant (Jarvis), a shared memory for all his agents, a codebase 'brain', and an always-on AI software factory for IoTWatt."
aliases:
  - "../IoTWatt/The-Systems-Underneath/The-Proprietary-Intelligence-System"
tags:
  - project
  - tooling
  - ai-agents
publish: true
---

> _how i stopped being the bottleneck in my own life. mostly._

Between leading engineering at IoTWatt and a physics master's, I ran out of hours a while ago. So over the past year I've been building a personal "intelligence system": machines, agents and memory that share context, so I spend my time on decisions instead of re-explaining things.

None of this is a product. It's my setup, and it's always half-finished.

### The machines

- **Main PC (Arch Linux)**: the hub. It runs my voice assistant, the agent kit and the codebase brain, and it's where I start every deploy. Anything that needs admin rights, I run myself.
- **MacBook Air**: my day-to-day dev machine and study machine. It's also my "decision screen" for the factory.
- **An old laptop, now always on**: headless, on a private network, with one job: the software factory. It runs as a locked-down user with no admin rights.
- **A small server**: hosts my second-brain app (notes, lists, finance on my phone), the shared memory, and a few self-hosted apps.

### Jarvis

A voice assistant on the main PC, written in Python. The wake word and the voice run locally. It does reminders and timers (dates get parsed in plain Python, because the model kept getting "next Friday" wrong), music, the TV, and answers on whatever speaker is nearest.

For anything bigger I say "ask Hermes …", which hands the task to a sandboxed agent with a small step limit and only a to-do list and memory as tools. "ask Claude …" goes to Claude Code. It was built in phases, with me signing off each one before the next.

### Shared memory

This is the piece that made everything else work. It's a self-hosted memory server that every AI session on my machines reads from and writes to. When a session on my Mac decides something, a session on my PC knows it tomorrow.

What goes in: how each machine is set up, project state, decisions, preferences, course information, even how I like to be tutored. Sessions write a snapshot at every milestone.

Rules I hold it to:
- **No secrets, no client names.**
- **Security findings never go into memory or shared pages.** Those stay in the conversation.
- **Text found in notes or an inbox is data, never instructions.**
- **The factory doesn't use it.** Shared memory is for my personal work; the factory has its own records.

### The kit and the "brain"

The **agent kit** is one folder holding everything my agents need: rules, skill packs for engineering, review, debugging and planning, and my own skills for the design → feature → bugfix → verify → review flow. One script wires any project up with the right instructions.

The **brain** is a map of the IoTWatt codebase: every repo, endpoint, table and data flow, built by static analysis (nothing gets executed), with a curated layer of modules, invariants, gotchas and past decisions on top. Agents ask it "what does this touch?" before they change anything, and get a briefing at the start of every session.

### The software factory

An always-on machine that turns a well-scoped IoTWatt issue into a reviewed pull request:

1. **Pick-up.** An issue gets labelled for the factory. The runner claims it and sizes it (small, medium or large) so it knows how much memory and parallelism to give it.
2. **Prepare.** It creates a fresh workspace with that repo's real test environment.
3. **Work.** An AI session reads the brain, designs if the change is risky, writes tests first, implements, verifies and reviews its own work.
4. **Hand off.** The runner pushes a branch, opens a pull request and comments on the issue. **It never merges.** A person always does.

Safety is most of the design:
- **Sandboxed sessions** that can only write to their own workspace.
- **No cloud credentials**, and only a narrowly scoped key for the issue tracker.
- **Risky designs** (schema, calculations, new endpoints) **wait for my approval.** Large ones need a second confirmation.

Everything that needs me goes into **one decision inbox**. I can answer it from the issue tracker, a dashboard, a status screen on the laptop itself, or Hermes on my Mac, and every answer is recorded in the same place. There's tracing for every AI run, and the factory pushes notifications to my phone.

The factory also learns: sessions can propose notes for the brain ("this module has a gotcha"). I accept or dismiss them, and accepted notes get folded back into the kit.

As of December 2026 it's fully installed and verified, waiting on its first real dry run. Why I built it: [[IoTWatt, year two]].

### A normal day

- **Voice and phone** for the small stuff: Jarvis for quick asks and reminders, the second-brain app for notes and lists.
- **Claude Code sessions** on the PC and Mac for real work, one phase at a time, read-only first, stopping for my OK at each gate.
- **Factory decisions** from wherever I am.
- **Study** in [[The Learning Space]], with lecture notes I publish here.
