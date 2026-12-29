cd "$(dirname "$0")"
cpus=($(python -c 'import os; print(*sorted(os.sched_getaffinity(0)))'))
i=0
for t in factorial entangled interaction routes; do taskset -c ${cpus[$i]} python experiment13.py --task $t --seeds 601,602,603,604,605,606,607,608,609,610 --models shallow_fast,shallow_dense_fast,compact_orthinit,compact_dense_fast,dense_matched,dense_fast,fused_orthinit --stage validation --out val_$t.csv >val_$t.log 2>&1 & i=$((i+1)); done; wait
