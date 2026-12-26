import fs from 'node:fs';
import {audit,parseCSV,METHODS,MODES} from './tdr.mjs';
const [file,threshold,direction='low',quota='.9',ratio='5',method='Minimax',mode='daily_eligible']=process.argv.slice(2);
if(!file||threshold===undefined){console.error('Usage: node cli.mjs INPUT.csv THRESHOLD [low|high] [quota] [miss:FA ratio] [method] [mode]');process.exit(2);}
try{console.log(JSON.stringify(audit(parseCSV(fs.readFileSync(file,'utf8')),{threshold,direction,quota,ratio,method,mode}),null,2));}catch(e){console.error('ERROR: '+e.message);process.exit(1);}
