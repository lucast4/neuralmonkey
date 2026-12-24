#!/bin/bash -e

##################
animal=Pancho

question=RULE_ANBMCK_STROKE
# datelist=(220909 230824 230829 231114 231116 250322) 
# datelist=(220902 220906 220907 220908 220909 250321 250322) # Two shapes (all)
datelist=(220902 220906 220907 220908 220909) # Two shapes (to get)

for date1 in "${datelist[@]}"
do
  logfile="../logs/analy_syntax_good_smfr_units-${animal}_${date1}.txt"
  touch ${logfile}
  echo ${logfile}
  python analy_syntax_good_smfr_units.py ${animal} ${date1} 2>&1 | tee ${logfile} &
  sleep 1m
done

sleep 2h
# sleep 1m

#################
animal=Diego

question=RULE_ANBMCK_STROKE
# datelist=(230726 230815 230816 230817 230913 230915 231118) # Good subset of dates, just for testing
# datelist=(230726 230815 230816 230817 230913 230915 231118) 
datelist=(240822 240827) # Two shapes (to get)

for date1 in "${datelist[@]}"
do
  logfile="../logs/analy_syntax_good_smfr_units-${animal}_${date1}.txt"
  touch ${logfile}
  echo ${logfile}
  python analy_syntax_good_smfr_units.py ${animal} ${date1} 2>&1 | tee ${logfile} &
  sleep 1m
done
