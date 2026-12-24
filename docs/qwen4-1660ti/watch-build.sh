#!/bin/bash
cd "$(dirname "$0")"
for x in {1..12}; do
 if grep -q -e 'error:' -e 'FAILED:' logs/{stock,fusion2}.build ; then break; fi
 if [ -s logs/stock.ldd ] && [ -s logs/fusion.ldd ];then break;fi
 sleep 5
done
date
for f in stock fusion2; do grep -E '^\[[0-9]+/|error:|FAILED:|build stopped' logs/$f.build|tail -n2|cut -c1-166;done
ps -C ninja -o pid,etime,args
