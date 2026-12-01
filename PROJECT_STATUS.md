# Project status

## Implemented

The repository contains the complete local pipeline: data checks, splits, frozen feature caching, baseline and fusion training, evaluation, explainability helpers, annotation agreement, a Streamlit interface, paper source, and scripts for repeatable runs.

## Pending evidence

The public Memotion 3 repository inspected for this project does not contain the labelled CSV or meme images. Until an authorised copy of those files is supplied, the following outputs must remain empty: processed splits, cached features, trained checkpoints, prediction files, result tables, figures, app screenshots, and paper metrics.

## Definition of done

1. Run the 200-sample smoke test on an authorised local dataset.
2. Run all requested models with seeds 0, 1, and 2.
3. Generate results, inspect the disagreement subset, and save explanation examples.
4. Fill the annotation sample independently by two team members.
5. Regenerate the paper tables, slides, and README results from saved artifacts.

## Public release checklist

- Confirm the Memotion 3 terms at the point of download.
- Do not commit data, cached features, checkpoints, or personal paths.
- Replace the contributor placeholders with truthful names and contributions.
- Verify each paper reference before submission.
- Confirm that MIT is suitable for the team before making the repository public.
