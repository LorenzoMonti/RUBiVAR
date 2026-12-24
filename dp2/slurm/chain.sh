#!/bin/bash
# tune -> eval -> lc on folds 0-4 for each model given, each step starting only once
# the previous one succeeded on every fold. GAIA_RELEASE / FOLD_SCHEME are passed on
# to every job. Run from dp2/:
#   GAIA_RELEASE=dr4 FOLD_SCHEME=dr3map slurm/chain.sh [--after JOBID] hgb vae ...
set -e
dep=""
if [ "$1" = "--after" ]; then dep="--dependency=afterok:$2"; shift 2; fi
tag="${GAIA_RELEASE:-dr3}-${FOLD_SCHEME:-default}"
for m in "$@"; do
  t=$(sbatch --parsable $dep --array=0-4 --job-name="rb-$tag-$m-tune" slurm/bench.sbatch "$m" tune)
  e=$(sbatch --parsable --dependency=afterok:$t --array=0-4 --job-name="rb-$tag-$m-eval" slurm/bench.sbatch "$m" eval)
  l=$(sbatch --parsable --dependency=afterok:$e --array=0-4 --job-name="rb-$tag-$m-lc" slurm/bench.sbatch "$m" lc)
  echo "$tag $m: tune $t -> eval $e -> lc $l"
done
