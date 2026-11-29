# Local baseline preparation

Scope: prepare B only for manual launch. Do not start a long run or access the server.
Preserve the seed-0 run, its frozen worktree, all original data and user edits.

1. Add a fixed 6000-successful-update profile with a common measured B0 clear reference;
   keep the numerical path and old engineering profile compatible. Test safe interruption,
   resume, integrity failures and the absence of performance-based early stopping.
2. Freeze a separate paired test set from the original 1000 test sources: clear plus
   fog/rain/lowlight at two severities (7000 views). Do not evaluate model metrics.
3. Build a CPU-only readiness checker for source identities, labels, split separation,
   renderer, model weights and environment. Treat GPU availability as a separate runtime check.
4. Add a manual launcher with exclusive process locking, UTF-8 logs, output protection,
   full input checks and a final free-memory guard. Test before implementation.
5. Run all relevant compatibility checks and actual read-only readiness checks. Review
   changes independently. Deliver an explicit command and log-tail command, without launching.

Assignments: protocol agent owns weather_online_training.py; test-data agent owns test
builder and audit; readiness agent owns baseline_readiness.py; root owns launcher/config/docs.
All work uses this separate checkout to avoid invalidating the previous run's frozen paths.
