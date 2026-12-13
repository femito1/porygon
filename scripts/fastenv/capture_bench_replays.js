'use strict';

// Enable Showdown's native challenge logs only in the opted-in benchmark process.
const path = require('node:path');
const replayDir = process.env.PORYGON_REPLAY_DIR;
if (!replayDir || !path.isAbsolute(replayDir)) throw new Error('Set an absolute PORYGON_REPLAY_DIR');
const config = require(path.resolve('config/config.js'));
config.logchallenges = true;
config.logsdir = replayDir;
