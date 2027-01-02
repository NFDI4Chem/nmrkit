#!/bin/sh
# For cron: 0 3 * * * /path/to/nmrkit/ops/daily-import/run.sh
# Options go to `dataset daily`, for example: run.sh --check
cd "$(dirname "$0")" || exit 2
PATH=/usr/local/bin:/usr/bin:/bin
if [ $# -gt 0 ]; then
    exec docker compose run --rm -T daily --bucket "${BUCKET:-nmr-data}" "$@"
fi
docker compose run --rm -T daily > last-run.log 2>&1
code=$?
echo "$(date '+%F %T') ended with $code" >> runs.log
exit $code
