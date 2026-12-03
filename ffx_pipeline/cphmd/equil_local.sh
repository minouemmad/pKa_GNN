#!/bin/bash
# usage: equil_local.sh [test] K...   equil.job protocol for a GPU machine without a scheduler
R=${CPHMD_ROOT:?}; [ -f $R/env.sh ] && source $R/env.sh
FFXC=${FFXC:?}
exec 9>$R/equil.lock; flock -n 9 || { echo "already running"; exit 1; }
ID=${CPHMD_ID:?}; S=${ID}_solv; CSTEPS=100000; NCYC=10; MODE=run
[ "$1" = test ] && { MODE=test; CSTEPS=2000; NCYC=1; shift; }
for K in "$@"; do
  PH=$(grep '^pH.Windows' $R/$ID/$S.key | awk -v f=$((K+2)) '{print $f}')
  D=$R/$ID/w$K; [ $MODE = test ] && D=$R/$ID/test
  mkdir -p $D; cd $D; cp -n $R/$ID/$S.key $R/$ID/${S}_min.pdb .
  echo "$(date) $(hostname) window $K pH $PH mode $MODE"
  prev=
  for t in 100 200 300; do
    n=${S}_${t}k
    done_c=$(cat $n.part*.log 2>/dev/null | grep -c "Completed  *$CSTEPS time steps")
    if [ $done_c -lt $NCYC ]; then
      if [ $done_c -eq 0 ]; then
        rm -f $n.dyn $n.esv $n.arc; cp ${S}_min.pdb $n.pdb
        [ -n "$prev" ] && cp $prev.dyn $n.dyn && cp $prev.esv $n.esv
      fi
      $FFXC -Dpj.nt=8 PhDynamics -Dplatform=OMM --mdE OpenMM --cycles $((NCYC-done_c)) --titrationSteps 1 --coordinateSteps $CSTEPS -t $t \
        -Dguess.titration.state=true -Dlambda.tautomer.initial=0.0 -Dfix.titration.lambda=true -Dfix.tautomer.lambda=true -Dkey=$S.key \
        -i Stochastic --dt 1.0 --pH $PH $n.pdb > $n.part$(date +%s).log 2>&1
      done_c=$(cat $n.part*.log | grep -c "Completed  *$CSTEPS time steps")
      [ $done_c -lt $NCYC ] && { echo "FAILED window $K at ${t}K ($done_c/$NCYC)"; exit 1; }
    fi
    echo "$(date) ${t}K done"; prev=$n
  done
  echo "EQUIL_DONE $ID $K"
done
