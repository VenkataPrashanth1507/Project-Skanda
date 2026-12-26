'use strict';
const fs = require('fs');
const assert = require('assert');
const html = fs.readFileSync('dashboard/index.html', 'utf8');
const js = fs.readFileSync('dashboard/app.js', 'utf8');
const sw = fs.readFileSync('dashboard/sw.js', 'utf8');
const manifest = JSON.parse(fs.readFileSync('dashboard/manifest.webmanifest', 'utf8'));
assert(manifest.icons && manifest.icons.length > 0, 'PWA manifest must declare at least one icon');
assert(fs.existsSync('dashboard/icon.svg'), 'PWA icon asset is missing');
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
const duplicates = ids.filter((id, i) => ids.indexOf(id) !== i);
assert.deepStrictEqual(duplicates, [], 'Duplicate HTML ids: ' + duplicates.join(', '));
const idSet = new Set(ids);
const refs = [...js.matchAll(/\$\('([^']+)'\)/g)].map(m => m[1]);
const missing = [...new Set(refs.filter(id => !idSet.has(id)))];
assert.deepStrictEqual(missing, [], 'Dashboard JS references missing HTML ids: ' + missing.join(', '));
for (const id of ['token','syncUniverse','startBulk','pauseBulk','runEngine','exportReport','candidateRows','auditList','clearData']) {
  assert(idSet.has(id), 'Missing required dashboard control: ' + id);
}
assert(js.includes('n_jobs=1'), 'Browser scikit-learn execution must be single-process');
assert(js.includes('expected_returns_allowed') && js.includes('probabilities_allowed'), 'Release output flags must be inspected');
assert(js.includes('UPSTOX_ACCESS_TOKEN') === false, 'Do not embed Upstox credentials in dashboard code');
assert(!/localStorage|sessionStorage/.test(js), 'Credentials/research must not use web storage');
assert(js.includes('DB_VERSION=3'), 'IndexedDB schema version missing');
assert(sw.includes('icon.svg'), 'Offline shell must cache the app icon');
assert(sw.includes('/engine/') && sw.includes('/data/'), 'Offline cache must include public engine and universe assets');
console.log(JSON.stringify({htmlIds: ids.length, selectorReferences: refs.length, uniqueSelectorReferences: new Set(refs).size, status: 'dashboard static validation passed'}, null, 2));
