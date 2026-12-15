#!/usr/bin/env bash
exec /vol/bitbucket/fr1226/gloria/.node/bin/node --cpu-prof --cpu-prof-dir=/tmp/cpuprof "$@"
