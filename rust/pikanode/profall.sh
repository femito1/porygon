ulimit -Su hard; R=/vol/bitbucket/fr1226/pikapro; D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/deep-20261215; rm -rf /tmp/cpuprof
bash $R/repo/rust/pikanode/prof.sh $R/repo $D/net.pt $R/repo/rust/pikanode/nodeprof.sh | tail -12; sleep 2
/vol/bitbucket/fr1226/gloria/.node/bin/node $R/repo/rust/pikanode/cpuprof.js /tmp/cpuprof/*.cpuprofile
