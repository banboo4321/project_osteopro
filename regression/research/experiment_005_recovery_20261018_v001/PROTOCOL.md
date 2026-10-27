# Experiment 005: explicitly authorized recovery amendment, 2026-10-18

The collaborator explicitly authorized completing experiment 005 after a read-only
review of the interruption. The original 50 scientific conditions remain fixed.
All 35 completed fits and the original interrupted sixth epoch remain untouched.
Only the 15 incomplete conditions will run in a new output group. The interrupted
fold2/seed2026/transformer_aux starts from scratch for all 50 epochs. Its six old
epochs remain a failed/incomplete attempt and are not included in the 50 valid
fits. No old checkpoint is loaded as initialization. Its first six epochs must
exactly match the original interrupted history; the normal 10-epoch reference
warmup also remains mandatory.

The original no-automatic-restart rule remains in force. This separately
registered recovery is based on explicit human authorization, not an automatic
resume. The original frozen implementation, target, hyperparameters, partitions,
scaler fitting populations, inner selection, mask registry and 59-image holdout
boundary remain as registered. The old group status is preserved as a stale
interruption trace. The recovery group's state becomes the current execution view.

The new group references completed original run directories with read-only-use
symlinks. The original engine is called only for missing run paths. It uses the
same original configuration and provenance hashes. Completed-run file inventories
are captured and rechecked. Recovery scripts and this amendment have their own
hash inventory outside the frozen scientific source. Reports and an explicit
artifact exporter include all 50 runs, following registered references without
omitting older weights behind directory symlinks.

No additional model conditions are added to this primary matrix. Literature
review and any later migration experiments must have separate records, scope,
registration and interpretation. Literature adaptation is not established novelty.
Any additional exploratory result must not replace an unfavorable registered fit.

Primary inference uses 330 unique patients, not seeds times patients. Missingness
uses the same 212 seven-level outer patients, 25 fixed masks each, errors averaged
within patients; report both absolute MAE and change versus seven levels. These
are previously explored development patients and internal outer-fold evaluation.
The collaborator reports mixed multicenter data without recoverable center IDs;
no center-held-out/external-validation claim can be made.

Stop on failure or disk space below the original 2 GiB threshold; never clean up
old files, silently change parameters, restart after failure, or evaluate holdout
images. Preserve all traces and report the issue.
