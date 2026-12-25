// API for /demos/wander/: turns a shared Google Maps list link into places.
import { answer } from './lists.mjs';

export default async req => {
  const [status, body] = await answer(new URL(req.url).searchParams.get('url'));
  // Shared by everyone for 10 minutes, so a busy day doesn't mean a Google request per visitor.
  const cache = status === 200 ? { 'netlify-cdn-cache-control': 'public, durable, max-age=600, stale-while-revalidate=3600', 'netlify-vary': 'query=url' } : {};
  return Response.json(body, { status, headers: { 'cache-control': 'no-cache', ...cache } });
};

export const config = { path: '/demos/wander/api/list', method: 'GET', rateLimit: { windowLimit: 60, windowSize: 60, aggregateBy: ['ip', 'domain'] } };
