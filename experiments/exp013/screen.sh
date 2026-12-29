cd "$(dirname "$0")"
for t in factorial entangled interaction routes; do python experiment13.py --task $t --seeds 501,502,503 --models compact_orthinit,compact_fast,compact_balance,shallow,shallow_fast,shallow_dense,compact_dense,compact_dense_fast --stage screen --out screen_$t.csv >screen_$t.log 2>&1 & done; wait
