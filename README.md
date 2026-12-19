# SystemVerilog Wiki

A searchable reference for SystemVerilog design and verification: language core,
RTL design, testbench architecture, UVM, and cocotb — with complete, copyable
code examples throughout.

**Live site:** https://luckymsk.github.io/systemverilog-wiki/

## What's here

- `index.html` + `assets/part-*.js` — the wiki itself (a light loader page
  with on-demand article parts; search, topic filters, copy buttons on
  every code block).
- `training-corpus/` — a clean-markdown mirror of the wiki's topics, kept in
  a consistent structure (opener, mechanism, worked example, pitfalls, summary)
  so it can be harvested directly as training data. Split into
  `part-01.md`, `part-02.md`, … at topic boundaries (the corpus outgrew
  GitHub's single-file upload limit in Dec 2026); concatenating the parts
  in order reproduces the full corpus byte-for-byte:
  `cat training-corpus/part-*.md > training-corpus.md`.

## Growing

The wiki grows continuously: one new training-grade topic at a time (async
FIFO/CDC, advanced SVA, UVM virtual sequences and RAL, cocotb BFMs, DPI-C, AXI,
formal basics, debugging, and more). This repo is a snapshot — refreshed daily.

Snapshot: Dec 19, 2026 — 731 articles (703 topics added since the Nov 21, 2026 launch edition).
