// No Keycloak calls: simulate token rotation and concurrent rejected API requests.
import { build } from 'esbuild';
import assert from 'node:assert/strict';
const compiled = await build({ entryPoints: ['src/lib/auth.ts'], bundle: true, write: false, format: 'esm', define: { 'import.meta.env': '{}' } });
const cookies = new Map();
globalThis.document = {
  get cookie() { return [...cookies].map(([k, v]) => `${k}=${v}`).join('; '); },
  set cookie(value) { const [pair] = value.split(';'); const [k, ...v] = pair.split('='); if (value.includes('1970')) cookies.delete(k); else cookies.set(k, v.join('=')); },
};
globalThis.window = { location: { origin: 'http://local', pathname: '/', search: '', assign() {} } };
const auth = await import(`data:text/javascript;base64,${Buffer.from(compiled.outputFiles[0].text).toString('base64')}`);
auth.setTokens('old-access', 'old-refresh');
let refreshes = 0;
globalThis.fetch = async (url, options) => {
  if (url.endsWith('/auth/refresh')) {
    refreshes++;
    assert.equal(JSON.parse(options.body).refresh_token, 'old-refresh');
    await new Promise(resolve => setTimeout(resolve, 20));
    return Response.json({ access_token: 'new-access', refresh_token: 'new-refresh' });
  }
  return new Response('', { status: options.headers.get('Authorization') === 'Bearer new-access' ? 200 : 401 });
};
const responses = await Promise.all(Array.from({ length: 8 }, () => auth.authFetch('/api/dashboard')));
assert.equal(refreshes, 1);
assert(responses.every(r => r.ok));
assert.equal(auth.getRefreshToken(), 'new-refresh');
auth.clearTokens();
cookies.set('refresh_token', 'only-refresh');
assert(auth.isAuthenticated());
globalThis.fetch = async () => new Response('', { status: 503 });
assert.equal(await auth.refreshAccessToken(), false);
assert.equal(auth.getRefreshToken(), 'only-refresh');
globalThis.fetch = async () => new Response('', { status: 401 });
assert.equal(await auth.refreshAccessToken(), false);
assert.equal(auth.getRefreshToken(), null);
console.log('Auth: single refresh, request retries, refresh-only session and temporary outage checks passed.');
