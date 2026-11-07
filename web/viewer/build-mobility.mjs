import {build} from 'esbuild';
import {resolve} from 'node:path';
// Only the existing viewer entry's overlay import is redirected. Historical files stay byte-identical.
await build({entryPoints:['web/viewer/mocap.js'],bundle:true,format:'iife',target:'chrome110',minify:true,
  outfile:process.argv[2],plugins:[{name:'mobility-overlay',setup(b){
    b.onResolve({filter:/^\.\/mechanics\.js$/},args=>args.importer.endsWith('/mocap.js')?
      {path:resolve('web/viewer/mobility-mechanics.js')}:undefined);
  }}]});
