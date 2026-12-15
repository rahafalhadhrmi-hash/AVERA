# Predictive assessment — prototype v1

Open an examined case, select Investigator Assistant, and click Generate investigative assessment. The existing Anthropic configuration is required. Regenerate the PDF through the existing report workflow to include the optional provisional section. The assessment is stored in the case analysis directory and invalidated when the manifest, examiner CSVs or descriptive flight context change. No detection thresholds were changed.

This version reuses the existing investigator prompt and citation gate; it does not add a new telemetry feature extractor, train a predictive model, validate intent, or fix the known semantic/unit and mixed-claim verifier weaknesses. All output is provisional and requires human review. Existing case data and credentials are not included. The tests use a mocked answerer and fingerprint; live API, full UI, PDF and real-case validation remain to be performed locally. Do not claim improved accuracy from these tests.
