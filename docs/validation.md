# Release validation and provenance

## What was checked during repository preparation

- All 16 original ZIP archives passed their CRC integrity checks and were extracted without compiled bytecode. Archive structure was flattened only where needed; historical Python files were retained unchanged. Local dependency copies are intentional.
- All 16 principal result tables parsed successfully, have ten seeds and expected row counts, and have unique composite row keys. The audit covers **23,040 main evaluation rows**, not independent training runs. E002 uniform rows correctly have no entropy coefficient. Coverage ranges and subset-sum counts are checked. E011–016 neural model task/seed grids are complete.
- E015's combined validation CSV was absent from its original ZIP but was available as a separately saved file. It was restored; the entire table matches the five original task CSVs when sorted by `(task, seed, model, decoder)`.
- All 95 historical Python source files compiled in memory. A basic token-pattern scan of the sources found no obvious common API-key/private-key patterns. This is **not** an exhaustive security, privacy, licensing or semantic audit. No additional claim is made about all legacy code paths.
- Headline results were recomputed from archived validation rows using a documented script. Paired intervals and exact comparisons are included in `results/headline_metrics.csv`. Publication figures are generated from those same raw tables.
- The new reference implementation's five unit tests passed. A live 100-step factorial demo completed; raw output is saved in `results/demo_smoke.json`. New reference code is intentionally separate from frozen archival code.
- E012's historical equivalence/gradient and independent route-reference verification script ran again: 12 model-pair checks and 24 route-reference checks passed. E015's historical XOR verification ran again: 24 local permutations, 30 paired coverage/accuracy checks and two zero-coupling loss equivalence checks passed. See `results/rechecked_exp012.json` and `results/rechecked_exp015.txt`.

The integrity checks verify the saved measurement structure and reproduce aggregate calculations. **They do not prove that every historical run is independently reproducible, correct, or free of methodological errors.** The original records and limitations remain visible. A one-seed, 100 ms E012 historical smoke rerun through the safe wrapper also completed; measured CSV and log are in `results/rerun_exp012_smoke.csv` and `results/rerun_smoke.log`. CI is supplied but has not run on GitHub in this packaging session.

## Known limitations and release decisions

- Historical archives include failed approaches, partial screening exports and recovery logs by design. E011 screening was recovered from rounded console records; E009 discarded damaged output and reran. E014–016 include recovery files. Use the original READMEs and cleaned aggregates, not raw partial files, for the primary claims.
- The strongest findings are specific to one synthetic task suite. E012 uses the same streaming decoder for both neural models in architecture comparisons; its decoder improvement is not exclusive to SCN. The classical route solver wins on its known-cost benchmark. E016 teacher and student are charged total CPU in the appropriate controls.
- Deployment bytes are tensor payloads assuming the expanded model alone is retained. No RAM or energy savings claim is made. Profiler peaks can miss allocator/system overhead. Model selection and multiple comparisons require caution.
- The demonstration uses fixed optimization steps and is not a timed replication. Its reference implementation is a cleaned adaptation of E008 and E012, not a claim to be the exact archival code.
- The project is substantially AI-assisted. No model weights, credentials, personal user information, private data, or raw image dataset are intentionally included. Public dataset loading is via scikit-learn.
- **Licensing:** no license was selected on the owner's behalf. Review ownership, any course/employer policies, third-party terms and AI-assisted attribution, and choose a license before granting others reuse rights. Public source visibility does not by itself grant permission to reuse the source. Dependencies retain their own licenses. No claim that code is free of third-party rights is made.

## Before making the repository public

1. Review all content and the attribution disclosure. Run `python -m pytest -q`, the demo, and at least one historical experiment personally.
2. Decide repository visibility and licensing. If appropriate, add a license through GitHub's license chooser after reviewing the terms.
3. Keep the negative results and clear separation between archive audit and independent replication. Add your own name/profile attribution and describe your actual contributions accurately.
4. After uploading, inspect the Actions workflow and review the rendered Markdown and figures. CI run status must be checked on GitHub itself.
