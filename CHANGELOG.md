# Changelog

## [0.2.0]

- Added: MIT `LICENSE`, and `"license": "MIT"` in `package.json`.
- Added: `/hkg-online <config.json>` runs the paper's streaming variant (Appendix A.2): memory starts empty, each item is answered before its label is revealed, and the builder revises the graph every 10 items. `/hkg-stop` cancels it and keeps the scores so far.
- Changed: the kernel's `runOnlineStream` takes `signal` and `onProgress`, asks the builder for one variant per revision, and no longer loses the stream to one failed executor call or builder turn.

## [0.1.1]

- Fixed: `pi install` failed with `lefthook: not found` unless `lefthook` was on `PATH`, because a `prepare` script ran `lefthook install` on every install. Installing the package now runs no lifecycle scripts; contributors run `bun run hooks` once per clone.
- Docs: README attribution and citation for the HarnessKG paper.

## [0.1.0]

- Initial release: deterministic HarnessKG kernel, Pi extension (compile/render tools, `/hkg-freeze`, `/hkg-evolve`, leakage guard), `harnesskg-builder` skill, and `/hkg-build`, `/hkg-mutate`, `/hkg-compress` prompts.
- Kernel built on `graphology` (Levi incidence graph), `zod`, `json-canonicalize`, `stopword`, `n-gram`, `minisearch`, `jsonrepair`, `cockatiel`, `pure-rand`, and `remeda`.
