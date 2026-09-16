#!/bin/bash -e

animal=$1
# get_all_events=0
# get_all_events_all=0
# use_spike_counts=0

if [[ $animal == Diego ]]; then

#   datelist=(230703)
#   datelist=(230703 230717 231013 231019 231024 230917 230808 230813 230827 230919 230905 230901 230912)
  datelist=(230717 231013 231019 231024 230917 230808 230813 230827 230919 230905 230901 230912)

elif [[ $animal == Pancho ]]; then
  
  datelist=()

else
  echo $animal
  echo "Error! Inputed non-existing animal" 1>&2
  exit 1
fi

######
for date1 in "${datelist[@]}"
do
  logfile="../logs/log_analy_population_trials_extract-${animal}_${date1}.txt"
  touch ${logfile}  
  echo ${logfile}
  python /home/lucas/code/neuralmonkey/neuralmonkey/classes/population_trials.py ${animal} ${date1} 2>&1 | tee ${logfile} &
  sleep 2m
done
# sleep 1m