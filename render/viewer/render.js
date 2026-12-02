/* global THREE */
// Headless multi-view renderer for block-grid builds (see render/test_builds.py for the JSON format).
//
// For each build it renders 5 fixed views — 4 angled corner views + 1 top-down — auto-framed to the
// build's bounding box, saves each view and a tiled sheet (<name>.png), all with real Minecraft
// block models/textures via prismarine-viewer.
//
// Usage:
//   node render.js --out <dir> build1.json [build2.json ...]
//   node render.js --out <dir> --pair a.json b.json      # also writes pair.png: A's 5 views over B's 5 views
//   --skip-existing   skip builds whose <name>.png already exists in <dir>
// A build that fails to render is logged and skipped (exit code 2); use render/client.py from Python, which
// renders in chunks of fresh processes (long sessions slow down and eventually time out).

global.THREE = require('three')
global.Worker = require('worker_threads').Worker
const { createCanvas } = require('node-canvas-webgl/lib')
const { createCanvas: create2d, loadImage } = require('canvas')
const { EventEmitter } = require('events')
const fs = require('fs')
const path = require('path')
const { Vec3 } = require('vec3')
const { Viewer, WorldView } = require('prismarine-viewer').viewer

const VERSION = '1.20.1'
const VIEW = 512 // px per view
const GROUND_Y = 64 // world y of the build's y=0 layer
const MARGIN = 4 // grass margin around the footprint
const FOV = 35 // degrees; narrow-ish to limit perspective distortion

const World = require('prismarine-world')(VERSION)
const Chunk = require('prismarine-chunk')(VERSION)
const Block = require('prismarine-block')(VERSION)
const mcData = require('minecraft-data')(VERSION)
const PLAINS = mcData.biomesByName.plains.id

// empty chunk with plains biome everywhere (biome 0 is badlands, which tints grass brown)
function newChunk () {
  const chunk = new Chunk()
  for (let y = chunk.minY; y < chunk.minY + chunk.worldHeight; y += 4) {
    for (let x = 0; x < 16; x += 4) {
      for (let z = 0; z < 16; z += 4) chunk.setBiome(new Vec3(x, y, z), PLAINS)
    }
  }
  return chunk
}

// 4 corner views (yaw around the build, pitch above it) + top-down
const VIEWS = [
  { name: 'ne', yaw: 45, pitch: 30 },
  { name: 'se', yaw: 135, pitch: 30 },
  { name: 'sw', yaw: 225, pitch: 30 },
  { name: 'nw', yaw: 315, pitch: 30 },
  { name: 'top', yaw: 0, pitch: 89.9 }
]

// "oak_stairs[facing=east]" -> stateId. Unspecified properties take the block's vanilla default
// (prismarine-block alone would pick the first listed value: waterlogged=true, open=true, ...).
const stateCache = new Map()
function stateId (blockString) {
  if (stateCache.has(blockString)) return stateCache.get(blockString)
  const m = blockString.replace(/^minecraft:/, '').match(/^([a-z0-9_]+)(?:\[(.*)\])?$/)
  if (!m) throw new Error(`bad block string: ${blockString}`)
  const info = mcData.blocksByName[m[1]]
  if (!info) throw new Error(`unknown block: ${blockString}`)
  const props = Block.fromStateId(info.defaultState, 0).getProperties()
  for (const kv of (m[2] || '').split(',').filter(Boolean)) {
    const [k, val] = kv.split('=')
    if (!(k in props)) throw new Error(`unknown property ${k} for ${m[1]}`)
    props[k] = val
  }
  const propStr = Object.entries(props).map(([k, val]) => `${k}=${val}`).join(',')
  const block = Block.fromString(`minecraft:${m[1]}${propStr ? `[${propStr}]` : ''}`, 0)
  stateCache.set(blockString, block.stateId)
  return block.stateId
}

function bounds (blocks) {
  // an empty build would give infinite bounds and an endless ground-fill loop in buildWorld
  if (!blocks.length) throw new Error('empty build (no blocks)')
  const min = [Infinity, Infinity, Infinity]
  const max = [-Infinity, -Infinity, -Infinity]
  for (const [x, y, z] of blocks) {
    const p = [x, y, z]
    for (let i = 0; i < 3; i++) { min[i] = Math.min(min[i], p[i]); max[i] = Math.max(max[i], p[i] + 1) }
  }
  return { min, max }
}

async function buildWorld (build) {
  const world = new World(newChunk)
  const { min, max } = bounds(build.blocks)
  // grass ground plane under the footprint (+ margin)
  const grass = stateId('grass_block[snowy=false]')
  const dirt = stateId('dirt')
  for (let x = min[0] - MARGIN; x < max[0] + MARGIN; x++) {
    for (let z = min[2] - MARGIN; z < max[2] + MARGIN; z++) {
      await world.setBlockStateId(new Vec3(x, GROUND_Y - 2, z), dirt)
      await world.setBlockStateId(new Vec3(x, GROUND_Y - 1, z), grass)
    }
  }
  for (const [x, y, z, i] of build.blocks) {
    await world.setBlockStateId(new Vec3(x, GROUND_Y + y, z), stateId(build.palette[i]))
  }
  return { world, min, max }
}

function waitFor (cond, timeoutMs = 20000) {
  return new Promise((resolve, reject) => {
    const t0 = Date.now()
    const tick = () => {
      if (cond()) return resolve()
      if (Date.now() - t0 > timeoutMs) return reject(new Error('timeout waiting for renderer'))
      setTimeout(tick, 10)
    }
    tick()
  })
}

class Renderer {
  constructor () {
    this.canvas = createCanvas(VIEW, VIEW)
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true })
    this.viewer = new Viewer(this.renderer)
    this.viewer.camera.fov = FOV
    this.viewer.camera.updateProjectionMatrix()
    this.emitter = new EventEmitter()
    this.viewer.listen(this.emitter)
  }

  async render (build) {
    const v = this.viewer
    v.setVersion(VERSION) // resets meshes from the previous build
    const { world, min, max } = await buildWorld(build)

    const c = [(min[0] + max[0]) / 2, GROUND_Y + (min[1] + max[1]) / 2, (min[2] + max[2]) / 2]
    const center = new Vec3(c[0], c[1], c[2])
    const extent = Math.max(max[0] - min[0], max[2] - min[2]) / 2 + MARGIN
    const viewDistance = Math.ceil(extent / 16) + 2
    const worldView = new WorldView(world, viewDistance, center, this.emitter)
    await worldView.init(center)
    await waitFor(() => v.world.material.map) // texture atlas loaded
    // Upstream waitForChunksToRender() can resolve early: a section queued by a neighbor column before its own
    // data reaches the worker is reported "finished" (empty), then re-queued. Wait until nothing is outstanding
    // AND the workers have been quiet for a few ticks (they poll every 50 ms).
    let lastUpdate = Date.now()
    const onUpdate = () => { lastUpdate = Date.now() }
    v.world.renderUpdateEmitter.on('update', onUpdate)
    await waitFor(() => v.world.sectionsOutstanding.size === 0 && Date.now() - lastUpdate > 200)
    v.world.renderUpdateEmitter.removeListener('update', onUpdate)

    // distance so the bounding sphere fits the (vertical) field of view
    const size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
    const radius = 0.5 * Math.hypot(...size)
    const dist = (radius / Math.sin((FOV / 2) * Math.PI / 180)) * 1.02

    const views = []
    for (const view of VIEWS) {
      const yaw = view.yaw * Math.PI / 180
      const pitch = view.pitch * Math.PI / 180
      const cam = v.camera
      cam.up.set(0, 1, 0)
      if (view.name === 'top') cam.up.set(0, 0, -1)
      cam.position.set(
        c[0] + dist * Math.cos(pitch) * Math.cos(yaw),
        c[1] + dist * Math.sin(pitch),
        c[2] + dist * Math.cos(pitch) * Math.sin(yaw)
      )
      cam.lookAt(c[0], c[1], c[2])
      this.renderer.render(v.scene, cam)
      views.push({ name: view.name, png: this.canvas.toBuffer('image/png') })
    }
    return views
  }
}

// 3x2 sheet: 5 views + an empty cell, thin gaps
async function tile (views) {
  const cols = 3
  const rows = 2
  const gap = 6
  const sheet = create2d(cols * VIEW + (cols - 1) * gap, rows * VIEW + (rows - 1) * gap)
  const ctx = sheet.getContext('2d')
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, sheet.width, sheet.height)
  for (let i = 0; i < views.length; i++) {
    const img = await loadImage(views[i].png)
    ctx.drawImage(img, (i % cols) * (VIEW + gap), Math.floor(i / cols) * (VIEW + gap))
  }
  return sheet
}

async function pairSheet (sheetA, sheetB) {
  const label = 80
  const gap = 20
  const out = create2d(sheetA.width + label, sheetA.height * 2 + gap)
  const ctx = out.getContext('2d')
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, out.width, out.height)
  ctx.fillStyle = '#000000'
  ctx.font = 'bold 56px sans-serif'
  ctx.textAlign = 'center'
  ctx.fillText('A', label / 2, sheetA.height / 2 + 20)
  ctx.fillText('B', label / 2, sheetA.height + gap + sheetB.height / 2 + 20)
  ctx.drawImage(sheetA, label, 0)
  ctx.drawImage(sheetB, label, sheetA.height + gap)
  return out
}

async function main () {
  const args = process.argv.slice(2)
  const outIdx = args.indexOf('--out')
  if (outIdx < 0) throw new Error('--out <dir> is required')
  const outDir = args[outIdx + 1]
  args.splice(outIdx, 2)
  const pair = args.includes('--pair')
  const skipExisting = args.includes('--skip-existing')
  const files = args.filter(a => a !== '--pair' && a !== '--skip-existing')
  if (pair && files.length !== 2) throw new Error('--pair needs exactly two build files')
  fs.mkdirSync(outDir, { recursive: true })

  let r = new Renderer()
  const sheets = []
  const times = []
  const failed = []
  for (const file of files) {
    const name = path.basename(file, '.json')
    if (skipExisting && !pair && fs.existsSync(path.join(outDir, `${name}.png`))) continue
    const build = JSON.parse(fs.readFileSync(file, 'utf8'))
    const t0 = Date.now()
    let views
    try {
      views = await r.render(build)
    } catch (e) {
      // one bad build shouldn't kill a batch: log it, start a fresh renderer, move on
      console.error(`FAILED ${name}: ${e.message}`)
      failed.push(name)
      r = new Renderer()
      continue
    }
    const sheet = await tile(views)
    times.push(Date.now() - t0)
    for (const v of views) fs.writeFileSync(path.join(outDir, `${name}_${v.name}.png`), v.png)
    fs.writeFileSync(path.join(outDir, `${name}.png`), sheet.toBuffer('image/png'))
    sheets.push(sheet)
    console.log(`${name}: ${build.blocks.length} blocks, ${times[times.length - 1]} ms`)
  }
  if (failed.length) console.error(`${failed.length} build(s) failed: ${failed.join(', ')}`)
  if (pair) {
    const p = await pairSheet(sheets[0], sheets[1])
    const name = `${path.basename(files[0], '.json')}_vs_${path.basename(files[1], '.json')}.png`
    fs.writeFileSync(path.join(outDir, name), p.toBuffer('image/png'))
    console.log(`pair: ${name}`)
  }
  const warm = times.slice(1)
  if (warm.length) console.log(`avg after first build: ${Math.round(warm.reduce((a, b) => a + b, 0) / warm.length)} ms/build`)
  process.exit(failed.length ? 2 : 0)
}

main().catch(e => { console.error(e); process.exit(1) })
