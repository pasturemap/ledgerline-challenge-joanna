# Release log

`releases.csv` lists product releases so the digest can say whether a support topic surge followed a release.

The challenge data room has one release note (the billing engine rewrite on March 16, 2026), so the file holds that one row. In production a daily job writes this file from GitHub releases or Jira fix versions.

| Column | What to put |
|---|---|
| released_on | Release date (YYYY-MM-DD) |
| name | Release name |
| source | Where the release note lives |
