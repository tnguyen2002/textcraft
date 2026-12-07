// Renderer that stays up: load a build once, then take pictures of it from any camera (render/scene.py drives it).
//
// One JSON request per line on stdin; one reply per request on stdout, as a line starting with "@@" followed by
// JSON (anything else on stdout is noise from libraries). Coordinates are the build's own: y = 0 is the first
// layer above the ground, and a block at (x, y, z) fills x..x+1, y..y+1, z..z+1.
//   {"op": "load", "path": "build.json"}   -> {"ok": true, "min": [x, y, z], "max": [x, y, z], "dist": d, "ms": n}
//       max is exclusive; dist is the camera distance from the build's centre at which all of it is in frame
//   {"op": "shot", "out": "a.png", "position": [x, y, z], "target": [x, y, z], "fov": 35, "up": [0, 1, 0]}
//                                           -> {"ok": true, "out": "a.png", "ms": n}
//   {"op": "quit"}
// A failed request answers {"ok": false, "error": "..."}; after a failed load the next load starts a fresh renderer.
//
// Usage: node serve.js [--size 768]     (pixels per side of each picture)

const fs = require('fs')
const readline = require('readline')
const { Renderer, GROUND_Y, FOV, VIEW } = require('./render.js')

const sizeIdx = process.argv.indexOf('--size')
const SIZE = sizeIdx > 0 ? Number(process.argv[sizeIdx + 1]) : VIEW

const reply = obj => process.stdout.write(`@@${JSON.stringify(obj)}\n`)
const world = p => [p[0], p[1] + GROUND_Y, p[2]]

let renderer = null
let loaded = false

async function handle (req) {
  const t0 = Date.now()
  if (req.op === 'load') {
    loaded = false
    if (!renderer) renderer = new Renderer(SIZE)
    const warned = []
    try {
      const build = JSON.parse(fs.readFileSync(req.path, 'utf8'))
      const f = await renderer.load(build, msg => { if (!warned.includes(msg)) warned.push(msg) })
      loaded = true
      return { ok: true, min: f.min, max: f.max, dist: f.dist, warnings: warned, ms: Date.now() - t0 }
    } catch (e) {
      renderer.close()
      renderer = null
      throw e
    }
  }
  if (req.op === 'shot') {
    if (!loaded) throw new Error('no build is loaded')
    const png = renderer.shoot({ position: world(req.position), target: world(req.target), up: req.up, fov: req.fov || FOV })
    fs.writeFileSync(req.out, png)
    return { ok: true, out: req.out, ms: Date.now() - t0 }
  }
  throw new Error(`unknown op ${JSON.stringify(req.op)}`)
}

async function main () {
  const rl = readline.createInterface({ input: process.stdin })
  for await (const line of rl) {
    if (!line.trim()) continue
    let req
    try { req = JSON.parse(line) } catch (e) { reply({ ok: false, error: 'bad JSON request' }); continue }
    if (req.op === 'quit') break
    try { reply(await handle(req)) } catch (e) { reply({ ok: false, error: String(e && e.message).split('\n')[0] }) }
  }
  process.exit(0)
}

main()
