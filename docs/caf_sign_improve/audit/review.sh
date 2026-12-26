#!/bin/bash
# After every training run: numbers by body part, content by geometry, movement traces and renders. CPU only, one after another.
# usage: review.sh <corpus> <run> [reference run = anchor]     -> outputs/caf_improve/review/<corpus>_<run>/
cd /home/haipd/SLP; c=$1; r=$2; b=${3:-anchor}; A=docs/caf_sign_improve/audit; o=outputs/caf_improve/review/${c}_$r; [ $b = anchor ] || o=${o}_vs_$b; mkdir -p $o
S="V23::V23 caf:anchor_$b::$b caf:anchor_$r::$r"; P="V23 caf:anchor_$b caf:anchor_$r"; L=outputs/caf_improve/logs
PYTHONPATH=.:src python $A/table.py $c anchor_$b V23 anchor_$r > $o/table.txt 2>&1
$A/run_prr.sh cpu look rev_look $c $S --out $o;            tail -4 $L/rev_look.log > $o/look.txt
$A/run.sh cpu traces rev_traces $c $o/traces.png $S;      cp $L/rev_traces.log $o/traces.txt
$A/run_prr.sh cpu parts rev_parts $c $P;                  cp $L/rev_parts.log $o/parts.txt
if [ $c = csl ]; then $A/run_prr.sh cpu human_parts rev_human $c $P; cp $L/rev_human.log $o/human_parts.txt; fi
if [ $c != how2sign ]; then $A/run_prr.sh cpu by_shape rev_shape $c caf:anchor_$b caf:anchor_$r; cp $L/rev_shape.log $o/by_shape.txt; fi
echo done > $o/done
