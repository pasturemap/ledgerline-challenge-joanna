# Definition changes

Any code change meant to move a number needs a row in `changes.csv` before it can merge.

| Column | What to put |
|---|---|
| id | Short name, for example `churn-on-contract-end` |
| effective_date | First week the new definition applies (YYYY-MM-DD) |
| metrics | Metrics that will change, separated by `;` (names from the weekly_numbers table, for example `arr;lost_arr;nrr`). Add `numbers_checks` if a check result will change |
| today | How it is counted today |
| from_now | How it will be counted from now on |
| why | The reason, in one sentence |
| approver, approver_role | Who signs off: VP Finance for ARR, retention, cash or overdue; Head of Sales for pipeline and bookings; Head of Support for support; COO for anything shown in the digest |
| approved_on | Date of sign-off. Leave empty until signed off |
| status | `proposed` until signed off, then `approved` |

The replay check allows differences only in metrics listed on an approved row. After the change merges, run `python scripts/replay_check.py --save-baseline` so the new numbers become the baseline. The digest shows a dated banner for the next four weeks and marks the affected metrics.
