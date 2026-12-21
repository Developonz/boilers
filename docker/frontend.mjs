import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createServer, request } from 'node:http';
import { resolve, sep, extname } from 'node:path';
import { fileURLToPath } from 'node:url';

const upstream = new URL(process.env.API_UPSTREAM || 'http://backend:8000');
const root = fileURLToPath(new URL('./dist', import.meta.url));
const apiPath = /^\/(?:api|auth|docs|redoc|openapi\.json)(?:\/|$)/;
const mime = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml',
  '.png': 'image/png', '.ico': 'image/x-icon', '.woff2': 'font/woff2',
};
const hop = new Set(['connection', 'keep-alive', 'proxy-authorization', 'proxy-authenticate',
  'te', 'trailer', 'transfer-encoding', 'upgrade']);

function headersForNextHop(headers) {
  const connection = new Set((headers.connection || '').toLowerCase().split(',').map(x => x.trim()));
  return Object.fromEntries(Object.entries(headers).filter(([name]) => !hop.has(name) && !connection.has(name)));
}

function proxy(req, res) {
  const target = request({
    hostname: upstream.hostname, port: upstream.port || 80, method: req.method,
    path: req.url, headers: headersForNextHop(req.headers),
  }, incoming => {
    res.writeHead(incoming.statusCode, headersForNextHop(incoming.headers));
    incoming.on('error', () => res.destroy());
    incoming.pipe(res);
  });
  target.setTimeout(330_000, () => target.destroy(new Error('API timeout')));
  target.on('error', () => {
    if (res.headersSent) res.destroy();
    else res.writeHead(502, { 'content-type': 'application/json' }).end('{"detail":"Backend unavailable"}');
  });
  res.on('close', () => target.destroy());
  req.pipe(target);
}

async function serve(req, res) {
  const path = decodeURIComponent(req.url.split('?')[0]);
  if (!path.startsWith('/') || path.includes('\\') || path.includes('\0')) {
    res.writeHead(400).end();
    return;
  }
  if (apiPath.test(path)) {
    proxy(req, res);
    return;
  }
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { allow: 'GET, HEAD' }).end();
    return;
  }
  let file = resolve(root, `.${path}`);
  if (file !== root && !file.startsWith(root + sep)) {
    res.writeHead(404).end();
    return;
  }
  let info = await stat(file).catch(() => null);
  if (!info?.isFile()) {
    if (path.startsWith('/assets/')) {
      res.writeHead(404).end();
      return;
    }
    file = resolve(root, 'index.html');
    info = await stat(file);
  }
  res.writeHead(200, {
    'content-type': mime[extname(file)] || 'application/octet-stream',
    'content-length': info.size,
    'cache-control': path.startsWith('/assets/') ? 'public, max-age=31536000, immutable' : 'no-cache',
  });
  if (req.method === 'HEAD') res.end();
  else {
    const stream = createReadStream(file);
    stream.on('error', () => res.destroy());
    res.on('close', () => stream.destroy());
    stream.pipe(res);
  }
}

createServer((req, res) => {
  serve(req, res).catch(error => {
    if (res.headersSent) res.destroy();
    else res.writeHead(error instanceof URIError ? 400 : 500).end();
  });
}).listen(Number(process.env.PORT || 8080), '0.0.0.0');
