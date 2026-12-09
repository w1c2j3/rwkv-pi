import { createServer } from 'node:http'
import { randomUUID } from 'node:crypto'
import { once } from 'node:events'
import { STOP_TEXTS } from '../dist/prompt.js'

// iRWKV exposes raw continuations and tokenization on separate OpenAI-style routes.
if (!process.env.RWKV_IRWKV_URL || !process.env.RWKV_MODEL) {
  throw new Error('Set RWKV_IRWKV_URL and RWKV_MODEL to use the iRWKV bridge.')
}
const endpoint = new URL(process.env.RWKV_IRWKV_URL)
if (!['http:', 'https:'].includes(endpoint.protocol) ||
    !['/', '/v1', '/v1/'].includes(endpoint.pathname) ||
    endpoint.username || endpoint.password || endpoint.search || endpoint.hash) {
  throw new Error('RWKV_IRWKV_URL must be an HTTP(S) origin or its /v1 API root.')
}
const upstream = endpoint.origin
const model = process.env.RWKV_MODEL
const port = Number(process.env.RWKV_IRWKV_PORT ?? 17884)
if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error('Invalid RWKV_IRWKV_PORT.')
const headers = process.env.RWKV_IRWKV_API_KEY
  ? { Authorization: 'Bearer ' + process.env.RWKV_IRWKV_API_KEY }
  : {}
const active = new Map()

function json(response, status, data) {
  response.writeHead(status, { 'content-type': 'application/json' })
  response.end(JSON.stringify(data))
}

async function payload(request) {
  const chunks = []
  let size = 0
  for await (const chunk of request) {
    size += chunk.length
    if (size > 2 * 1024 * 1024) throw new RangeError('Request exceeds 2 MiB')
    chunks.push(chunk)
  }
  const input = JSON.parse(Buffer.concat(chunks).toString('utf8'))
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new SyntaxError('Expected a JSON object')
  return input
}

function post(path, body, signal) {
  return fetch(upstream + path, {
    method: 'POST', headers: { ...headers, 'content-type': 'application/json' },
    body: JSON.stringify(body), signal,
  })
}

async function* events(body) {
  let pending = ''
  const decoder = new TextDecoder()
  for await (const chunk of body) {
    pending += decoder.decode(chunk, { stream: true })
    let index
    while ((index = pending.indexOf('\n')) !== -1) {
      const line = pending.slice(0, index).trimEnd()
      pending = pending.slice(index + 1)
      if (line.startsWith('data:')) yield line.slice(5).trim()
    }
  }
  if (pending.trim()) throw new Error('Incomplete upstream SSE')
}

async function completion(input, response, controller) {
  if (input.model !== model || !Array.isArray(input.contents) || input.contents.length !== 1 ||
      typeof input.contents[0] !== 'string' || input.stream !== true ||
      !Number.isSafeInteger(input.max_tokens) || input.max_tokens < 1 ||
      !Array.isArray(input.stop) || !input.stop.includes('<EOD>') ||
      input.stop.some(stop => !STOP_TEXTS.includes(stop))) {
    return json(response, 400, { error: 'Expected one streamed RWKV continuation with supported stop markers' })
  }
  if (['adapter_id', 'adapter_version', 'adapter_scale', 'state_id'].some(key => input[key] !== undefined)) {
    return json(response, 400, { error: 'This LAN model does not use Lightning adapter or state IDs' })
  }
  const stops = input.stop
  // iRWKV accepts at most four server-side stop strings. Scan for the rest locally.
  const serverStops = stops.slice(0, 4)
  const remote = await post('/v1/completions', {
    model, prompt: input.contents[0], stream: true, max_tokens: input.max_tokens,
    stop: serverStops, include_stop_str_in_output: true, ignore_eos: true,
    stop_token_ids: [0], add_special_tokens: false,
    temperature: input.temperature, top_p: input.top_p, top_k: input.top_k,
    presence_penalty: input.alpha_presence, frequency_penalty: input.alpha_frequency, penalty_decay: input.alpha_decay,
  }, controller.signal)
  if (!remote.ok) return json(response, remote.status, { error: await remote.text() })
  if (!remote.body) throw new Error('Missing upstream continuation stream')

  const id = randomUUID()
  active.set(id, controller)
  response.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' })
  const write = async (value) => {
    if (!response.write('data: ' + (typeof value === 'string' ? value : JSON.stringify(value)) + '\n\n')) {
      await once(response, 'drain', { signal: controller.signal })
    }
  }
  const chunk = (content, finish_reason = null, matched_stop) =>
    write({ id, choices: [{ index: 0, delta: { content }, finish_reason, matched_stop }] })
  const hold = Math.max(...stops.map(stop => stop.length)) - 1
  let pending = ''
  let finish
  let matchedStop
  let verified = false

  try {
    for await (const event of events(remote.body)) {
      if (event === '[DONE]') {
        verified = true
        break
      }
      const data = JSON.parse(event)
      if (data.error) throw new Error(data.error.message || 'Upstream stream error')
      const choice = data.choices?.[0]
      if (!choice) continue

      if (matchedStop === undefined) {
        pending += choice.text ?? ''
        let boundary = pending.length
        for (const stop of stops) {
          const index = pending.indexOf(stop)
          if (index >= 0 && index < boundary) {
            boundary = index
            matchedStop = stop
          }
        }
        if (matchedStop !== undefined) {
          pending = pending.slice(0, boundary)
          if (!serverStops.includes(matchedStop)) {
            finish = 'stop'
            verified = true
            break
          }
        }
      }
      if (choice.finish_reason) {
        finish = choice.finish_reason
        if (choice.stop_reason === 0) matchedStop ??= '<EOD>'
        else if (stops.includes(choice.stop_reason)) matchedStop ??= choice.stop_reason
      }
      if (!finish && pending.length > hold) {
        await chunk(pending.slice(0, -hold))
        pending = pending.slice(-hold)
      }
    }
    const validFinish = finish === 'stop' ? Boolean(matchedStop) : finish === 'length' && !matchedStop
    if (!verified || !validFinish) throw new Error('Upstream stopped without a verified completion boundary')
    await chunk(pending + (matchedStop ?? ''), finish, matchedStop)
    await write('[DONE]')
    response.end()
  } finally {
    active.delete(id)
  }
}

async function forwardJson(response, remote) {
  const body = await remote.text()
  response.writeHead(remote.status, { 'content-type': 'application/json' })
  response.end(body)
}

const server = createServer(async (request, response) => {
  const controller = new AbortController()
  response.once('close', () => controller.abort())
  try {
    if (request.method === 'GET' && request.url === '/v1/models') {
      return await forwardJson(response, await fetch(upstream + '/v1/models', { headers, signal: controller.signal }))
    }
    if (request.method !== 'POST') return json(response, 404, { error: 'Unknown route' })
    if (request.headers.origin || request.headers['content-type']?.split(';')[0] !== 'application/json') {
      return json(response, 415, { error: 'Expected a local JSON client' })
    }
    if (request.url === '/v1/tokens/count') {
      const input = await payload(request)
      if (typeof input.text !== 'string') return json(response, 400, { error: 'Expected text' })
      return await forwardJson(response, await post('/tokenize', {
        model, prompt: input.text, add_special_tokens: false,
      }, controller.signal))
    }
    if (request.url === '/v1/batch/completions') return await completion(await payload(request), response, controller)
    if (request.url === '/v1/server/stop') {
      const input = await payload(request)
      active.get(input.request_id)?.abort()
      return json(response, 200, { ok: true })
    }
    return json(response, 404, { error: 'Unknown route' })
  } catch (error) {
    if (response.destroyed) return
    if (response.headersSent) {
      response.end('data: ' + JSON.stringify({ error: { message: error.message } }) + '\n\n')
    } else {
      const status = error instanceof SyntaxError ? 400 : error instanceof RangeError ? 413 : 502
      json(response, status, { error: error.message })
    }
  }
})
server.listen(port, '127.0.0.1', () => {
  console.log('RWKV Pi protocol bridge listening on 127.0.0.1:' + server.address().port)
})
