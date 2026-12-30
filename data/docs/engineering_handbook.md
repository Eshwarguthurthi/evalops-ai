# Engineering Handbook

Production deployments happen on Monday to Thursday between 10 AM and 3 PM. Deployments on Friday require approval from the engineering director. Every pull request needs 2 approving reviews and a passing test suite before it can be merged.

The on-call rotation lasts one week and starts on Wednesday. On-call engineers must acknowledge a critical alert within 15 minutes. On-call engineers receive an allowance of 4,000 rupees per week.

A severity 1 incident means customers cannot place orders. A written postmortem is required within 5 working days of every severity 1 incident. Postmortems are blameless and are shared with the whole engineering team.

The order service uses PostgreSQL and the product search service uses OpenSearch. Database backups run every 6 hours and are kept for 35 days. The recovery time objective for the order service is 2 hours.
