# Blind review of reply decisions

A person can check whether the automated rubric reflects their own decisions on 50 public support replies. The review page shows the current message and its earlier context. It omits future messages, scores, automated labels and rationales.

## Review the replies

Open the **Blind review** link on the Slack routing tab. For a reviewer who has never seen the results, create the offline page and give them just the HTML file.

```sh
.venv/bin/python -m backend.slack_benchmark.blind_review create ~/Downloads/Agno-Blind-Review.html
```

Open the file in a browser. Use the buttons or press **1** to reply, **2** to skip or **3** if the decision is ambiguous. Judge the latest message using the displayed context alone. Use the arrows or menu to revisit a decision.

Each choice saves to the current browser when storage is available. Use **Export progress** for a backup. Use **Load saved JSON** to move between browsers or between the offline and local server versions. The downloaded JSON contains the decisions and a baseline fingerprint. Keep it private.

After all 50 decisions, confirm personal review only if you completed the sheet without seeing the automated labels or scores. Click **Export decisions**. A self-attestation records the reviewer’s statement. It cannot prove who completed the review.

## Score the exported decisions

```sh
.venv/bin/python -m backend.slack_benchmark.blind_review score ~/Downloads/agno-review-50.json
```

Incomplete or unconfirmed reviews show progress only. A complete, confirmed sheet yields exact agreement across three categories. The confusion matrix has automated labels on rows and reviewer decisions on columns. Binary comparisons count missed requests and unnecessary calls using reviewer decisions. They exclude replies the reviewer marked ambiguous.

The audit uses the frozen model scores and thresholds. It never overwrites baseline data, app review labels or model settings. A different baseline fingerprint requires a new review.

## Sampling and limits

The program allocates 50 slots in proportion to automated label counts in the locked split, using largest remainders. It visits rarer categories first and selects by a fixed hash of each sample ID. Each thread contributes at most one reply. A separate hash determines display order. This limits repeated context across the exercise.

This is a small stratified check of public support conversations. The thread cap changes inclusion probabilities. Report agreement on this sample alone. The result cannot establish production Slack accuracy or agreement between two human reviewers.

## Verify the interface

Run `node scripts/blind_review_audit.mjs ~/Downloads/Agno-Blind-Review.html` with Chrome installed. The script inspects the review page at two widths, then uses a synthetic packet in a temporary profile for decisions, reload and export tests.
