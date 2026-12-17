// Print the wasm's scene catalog (rc_catalog: scenes, default scene, debug views) as JSON. web/build.sh writes it to
// pkg/catalog.json, which the page reads to list the scenes before any scene has loaded. Needs no GPU: the instance
// isn't started (main.rs main), only asked for the list.
import { readFileSync } from 'node:fs';

const { initSync, rc_catalog } = await import(new URL('./pkg/surface-rc.js', import.meta.url));
initSync({ module: readFileSync(new URL('./pkg/surface-rc_bg.wasm', import.meta.url)) });
process.stdout.write(rc_catalog());
