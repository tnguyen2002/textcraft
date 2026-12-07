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
// A build that fails to render is logged ("FAILED <name>: <reason>" on stderr) and skipped (exit code 2); a block
// the renderer does not know is left out with a "WARN <name>: ..." line. Use render/client.py from Python, which
// renders in chunks of fresh processes.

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
const MAX_Y = 255 - GROUND_Y // the mesher only builds sections below world y = 256
const STALL_MS = Number(process.env.TEXTCRAFT_RENDER_STALL_MS) || 120000 // give up after this long without progress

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
// A block name that does not exist gives null (the block is left out); a property or value the block does not
// have is ignored (prismarine-block would turn a bad value into the state of some other block). Both are reported
// through `warn`, once per block string.
const stateCache = new Map()
function stateId (blockString, warn = () => {}) {
  if (stateCache.has(blockString)) return stateCache.get(blockString)
  const m = typeof blockString === 'string' && blockString.replace(/^minecraft:/, '').match(/^([a-z0-9_]+)(?:\[(.*)\])?$/)
  const info = m && mcData.blocksByName[m[1]]
  let id = null
  if (!info) {
    warn(`unknown block ${JSON.stringify(blockString)}, left out`)
  } else {
    const props = Block.fromStateId(info.defaultState, 0).getProperties()
    const allowed = {}
    for (const st of info.states || []) allowed[st.name] = st.type === 'bool' ? ['true', 'false'] : st.values.map(String)
    for (const kv of (m[2] || '').split(',').filter(Boolean)) {
      const [k, val] = kv.split('=').map(t => t.trim())
      if (!(k in allowed) || !allowed[k].includes(val)) {
        warn(`${m[1]} has no ${k}=${val}, ignored`)
        continue
      }
      props[k] = val
    }
    const propStr = Object.entries(props).map(([k, val]) => `${k}=${val}`).join(',')
    id = Block.fromString(`minecraft:${m[1]}${propStr ? `[${propStr}]` : ''}`, 0).stateId
  }
  stateCache.set(blockString, id)
  return id
}

// prismarine-viewer has no model for the blocks the game draws as block entities (beds, chests, signs, banners,
// heads, shulker boxes, ...), so they would be invisible. Give each a plain box in a matching texture.
const HEADS = { skeleton: 'bone_block', wither_skeleton: 'coal_block', zombie: 'green_terracotta', player: 'brown_terracotta', creeper: 'lime_concrete', dragon: 'black_concrete', piglin: 'pink_terracotta' }
function addStandIns (states) {
  const model = (donor, boxes) => {
    const v = Object.values(states[donor].variants)[0]
    const d = (Array.isArray(v) ? v[0] : v).model
    const faces = Object.fromEntries(Object.entries(d.elements[0].faces).map(([f, face]) => [f, { texture: face.texture }]))
    return { textures: d.textures, ao: true, elements: boxes.map(([from, to]) => ({ from, to, faces })) }
  }
  // free-standing: one model; on a wall: the model sits against the block's south side for facing=north
  const stand = (donor, boxes) => ({ '': { model: model(donor, boxes) } })
  const wall = (donor, boxes) => Object.fromEntries([['north', 0], ['east', 90], ['south', 180], ['west', 270]]
    .map(([f, y]) => [`facing=${f}`, { model: model(donor, boxes), y }]))
  const rules = [
    [/^(.+)_bed$/, m => stand(`${m[1]}_wool`, [[[0, 0, 0], [16, 9, 16]]])],
    [/^(trapped_)?chest$/, () => stand('oak_planks', [[[1, 0, 1], [15, 14, 15]]])],
    [/^ender_chest$/, () => stand('obsidian', [[[1, 0, 1], [15, 14, 15]]])],
    [/^(?:(.+)_)?shulker_box$/, m => stand(m[1] ? `${m[1]}_concrete` : 'purpur_block', [[[0, 0, 0], [16, 16, 16]]])],
    [/^(.+)_wall_(?:skull|head)$/, m => wall(HEADS[m[1]], [[[4, 4, 8], [12, 12, 16]]])],
    [/^(.+)_(?:skull|head)$/, m => stand(HEADS[m[1]], [[[4, 0, 4], [12, 8, 12]]])],
    [/^(.+)_wall_banner$/, m => wall(`${m[1]}_wool`, [[[2, -14, 15], [14, 14, 16]]])],
    [/^(.+)_banner$/, m => stand(`${m[1]}_wool`, [[[2, 0, 7.5], [14, 30, 8.5]]])],
    [/^(.+)_wall_hanging_sign$/, m => stand(`${m[1]}_planks`, [[[1, 0, 7.5], [15, 10, 8.5]]])],
    [/^(.+)_hanging_sign$/, m => stand(`${m[1]}_planks`, [[[1, 0, 7.5], [15, 10, 8.5]]])],
    [/^(.+)_wall_sign$/, m => wall(`${m[1]}_planks`, [[[0, 4.5, 15], [16, 12.5, 16]]])],
    [/^(.+)_sign$/, m => stand(`${m[1]}_planks`, [[[0, 8, 7.5], [16, 16, 8.5]], [[7, 0, 7.5], [9, 8, 8.5]]])],
    [/^conduit$/, () => stand('dark_prismarine', [[[5, 5, 5], [11, 11, 11]]])],
    [/^decorated_pot$/, () => stand('terracotta', [[[1, 0, 1], [15, 16, 15]]])]
  ]
  for (const [name, state] of Object.entries(states)) {
    const only = state.variants && Object.keys(state.variants).length === 1 && state.variants['']
    if (!only || !only.model || only.model.elements.length) continue // it has a real model
    for (const [re, make] of rules) {
      const m = name.match(re)
      if (!m) continue
      try { state.variants = make(m) } catch (e) { /* no such donor texture: leave it invisible */ }
      break
    }
  }
  return states
}
const BLOCK_STATES = addStandIns(require(`prismarine-viewer/public/blocksStates/${VERSION}.json`))

// Check the build and resolve its palette. Returns the blocks that will be drawn as [x, y, z, stateId] and their
// bounds; blocks the renderer does not know and air are left out (they must not widen the frame either).
function prepare (build, warn) {
  if (!build || !Array.isArray(build.palette) || !Array.isArray(build.blocks)) {
    throw new Error('not a build: expected {"palette": [...], "blocks": [[x, y, z, palette_index], ...]}')
  }
  const ids = build.palette.map(b => stateId(b, warn))
  const air = new Set(['air', 'cave_air', 'void_air'].map(n => mcData.blocksByName[n].defaultState))
  const blocks = []
  const min = [Infinity, Infinity, Infinity]
  const max = [-Infinity, -Infinity, -Infinity]
  for (const b of build.blocks) {
    if (!Array.isArray(b) || b.length < 4 || !b.every(Number.isInteger)) throw new Error(`bad block entry ${JSON.stringify(b)}`)
    const [x, y, z, i] = b
    if (i < 0 || i >= ids.length) throw new Error(`block ${JSON.stringify(b)} points outside the palette (${ids.length} entries)`)
    if (y < 0 || y > MAX_Y) throw new Error(`block ${JSON.stringify(b)}: y must be 0..${MAX_Y}`)
    if (Math.abs(x) > 4096 || Math.abs(z) > 4096) throw new Error(`block ${JSON.stringify(b)} is too far out`)
    if (ids[i] === null || air.has(ids[i])) continue
    blocks.push([x, y, z, ids[i]])
    const p = [x, y, z]
    for (let k = 0; k < 3; k++) { min[k] = Math.min(min[k], p[k]); max[k] = Math.max(max[k], p[k] + 1) }
  }
  // an empty build would give infinite bounds and an endless ground-fill loop in buildWorld
  if (!blocks.length) throw new Error(build.blocks.length ? 'empty build (no block the renderer can draw)' : 'empty build (no blocks)')
  return { blocks, min, max }
}

async function buildWorld (build, warn) {
  const world = new World(newChunk)
  const { blocks, min, max } = prepare(build, warn)
  // grass ground plane under the footprint (+ margin)
  const grass = stateId('grass_block[snowy=false]')
  const dirt = stateId('dirt')
  for (let x = min[0] - MARGIN; x < max[0] + MARGIN; x++) {
    for (let z = min[2] - MARGIN; z < max[2] + MARGIN; z++) {
      await world.setBlockStateId(new Vec3(x, GROUND_Y - 2, z), dirt)
      await world.setBlockStateId(new Vec3(x, GROUND_Y - 1, z), grass)
    }
  }
  for (const [x, y, z, id] of blocks) {
    await world.setBlockStateId(new Vec3(x, GROUND_Y + y, z), id)
  }
  return { world, min, max }
}

// Resolve when cond() holds. Fails only when nothing has happened for STALL_MS (`lastProgress()` is the time of
// the last sign of life): on a busy machine a big build can take minutes, and that is not a failure.
function waitFor (cond, what, lastProgress) {
  return new Promise((resolve, reject) => {
    const t0 = Date.now()
    const tick = () => {
      if (cond()) return resolve()
      const idle = Date.now() - Math.max(t0, lastProgress ? lastProgress() : 0)
      if (idle > STALL_MS) return reject(new Error(`timeout: ${what} (no progress for ${Math.round(idle / 1000)} s)`))
      setTimeout(tick, 10)
    }
    tick()
  })
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

// Wait until every section has been meshed with its final contents.
//
// sectionsOutstanding alone is not enough: it is a set, so when a section is queued twice (by a neighbour column,
// then by its own) the worker's first answer clears it while the second meshing is still to come, and the frame
// would be drawn with a stale or missing section. (Waiting for the workers to "go quiet" only hides this while the
// machine is idle.) So, once the set is empty, send every worker a marker it answers as soon as it reads it: a
// section in a column that does not exist. Workers read messages in order and mesh everything queued in one go on
// a 50 ms timer, so after three markers, sent at least a timer period apart, each worker has read every earlier
// request, run a meshing pass over all of them and delivered the results.
let markers = 0
async function waitForMeshes (wr) {
  let last = Date.now()
  const onUpdate = () => { last = Date.now() }
  const idle = () => wr.sectionsOutstanding.size === 0
  wr.renderUpdateEmitter.on('update', onUpdate)
  try {
    await waitFor(idle, 'meshing the build', () => last)
    for (let round = 0; round < 3; round++) {
      if (round) await sleep(100)
      const n = wr.workers.length
      for (let w = 0; w < n; w++) wr.setSectionDirty(new Vec3(16 * (n * (100000 + markers) + w), 0, 0))
      markers++
      await waitFor(idle, 'meshing the build', () => last)
    }
  } finally {
    wr.renderUpdateEmitter.removeListener('update', onUpdate)
  }
}

class Renderer {
  constructor (size = VIEW) {
    this.canvas = createCanvas(size, size)
    try {
      this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true })
    } catch (e) {
      // headless-gl returned no context; three.js then dies with an unrelated-looking TypeError
      throw new Error('cannot create a WebGL context (headless-gl). On macOS the process must belong to the ' +
        'logged-in GUI session: start it from a terminal opened after the last login')
    }
    this.viewer = new Viewer(this.renderer)
    this.viewer.world.blockStatesData = BLOCK_STATES
    this.viewer.camera.fov = FOV
    this.viewer.camera.updateProjectionMatrix()
    this.emitter = new EventEmitter()
    this.viewer.listen(this.emitter)
  }

  // stop the meshing threads of a renderer that is being replaced
  close () {
    for (const w of this.viewer.world.workers) w.terminate()
  }

  // Mesh a build and keep it loaded for shoot(). Returns its frame: centre `c` (world coordinates), the camera
  // distance `dist` at which the whole build fits the default field of view, and its bounds in build coordinates.
  async load (build, warn) {
    const v = this.viewer
    // setVersion drops the previous build's meshes from the scene but frees neither their buffers nor the
    // WorldView (and through it the whole previous world) still listening on the emitter
    for (const mesh of Object.values(v.world.sectionMeshs)) mesh.geometry.dispose()
    this.emitter.removeAllListeners('mouseClick')
    v.world.sectionsOutstanding.clear()
    v.setVersion(VERSION) // resets meshes from the previous build
    const { world, min, max } = await buildWorld(build, warn)

    const c = [(min[0] + max[0]) / 2, GROUND_Y + (min[1] + max[1]) / 2, (min[2] + max[2]) / 2]
    const center = new Vec3(c[0], c[1], c[2])
    const extent = Math.max(max[0] - min[0], max[2] - min[2]) / 2 + MARGIN
    const viewDistance = Math.ceil(extent / 16) + 2
    const worldView = new WorldView(world, viewDistance, center, this.emitter)
    await worldView.init(center)
    await waitFor(() => v.world.material.map, 'loading the texture atlas')
    await waitForMeshes(v.world)

    // distance so the bounding sphere fits the (vertical) field of view
    const size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
    const radius = 0.5 * Math.hypot(...size)
    const dist = (radius / Math.sin((FOV / 2) * Math.PI / 180)) * 1.02
    v.camera.far = Math.max(1000, dist + radius + 64) // never clip the far side of the build
    v.camera.updateProjectionMatrix()
    this.frame = { c, dist, radius, min, max }
    return this.frame
  }

  // One picture of the loaded build: camera at `position` looking at `target` (world coordinates), as PNG bytes.
  shoot ({ position, target, up = [0, 1, 0], fov = FOV }) {
    const cam = this.viewer.camera
    cam.fov = fov
    cam.updateProjectionMatrix()
    cam.up.set(up[0], up[1], up[2])
    cam.position.set(position[0], position[1], position[2])
    cam.lookAt(target[0], target[1], target[2])
    this.renderer.render(this.viewer.scene, cam)
    return this.canvas.toBuffer('image/png')
  }

  async render (build, warn) {
    const { c, dist } = await this.load(build, warn)
    const views = []
    for (const view of VIEWS) {
      const yaw = view.yaw * Math.PI / 180
      const pitch = view.pitch * Math.PI / 180
      const position = [
        c[0] + dist * Math.cos(pitch) * Math.cos(yaw),
        c[1] + dist * Math.sin(pitch),
        c[2] + dist * Math.cos(pitch) * Math.sin(yaw)
      ]
      const up = view.name === 'top' ? [0, 0, -1] : [0, 1, 0]
      views.push({ name: view.name, png: this.shoot({ position, target: c, up }) })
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
    const t0 = Date.now()
    const warned = new Set()
    const warn = msg => { if (!warned.has(msg)) { warned.add(msg); console.error(`WARN ${name}: ${msg}`) } }
    let build, views
    try {
      build = JSON.parse(fs.readFileSync(file, 'utf8'))
      views = await r.render(build, warn)
    } catch (e) {
      // one bad build shouldn't kill a batch: log it, start a fresh renderer, move on
      console.error(`FAILED ${name}: ${String(e.message).split('\n')[0]}`)
      failed.push(name)
      r.close()
      r = new Renderer()
      continue
    }
    const sheet = await tile(views)
    times.push(Date.now() - t0)
    for (const v of views) fs.writeFileSync(path.join(outDir, `${name}_${v.name}.png`), v.png)
    // the sheet marks the build as done (--skip-existing): never leave a half-written one behind
    const tmp = path.join(outDir, `${name}.png.${process.pid}.tmp`)
    fs.writeFileSync(tmp, sheet.toBuffer('image/png'))
    fs.renameSync(tmp, path.join(outDir, `${name}.png`))
    sheets.push(sheet)
    console.log(`${name}: ${build.blocks.length} blocks, ${times[times.length - 1]} ms`)
  }
  if (failed.length) console.error(`${failed.length} build(s) failed: ${failed.join(', ')}`)
  if (pair && sheets.length === 2) {
    const p = await pairSheet(sheets[0], sheets[1])
    const name = `${path.basename(files[0], '.json')}_vs_${path.basename(files[1], '.json')}.png`
    fs.writeFileSync(path.join(outDir, name), p.toBuffer('image/png'))
    console.log(`pair: ${name}`)
  }
  const warm = times.slice(1)
  if (warm.length) console.log(`avg after first build: ${Math.round(warm.reduce((a, b) => a + b, 0) / warm.length)} ms/build`)
  process.exit(failed.length ? 2 : 0)
}

module.exports = { Renderer, GROUND_Y, FOV, VIEW }

// the last line says why, for render/client.py
if (require.main === module) {
  main().catch(e => { console.error(e); console.error(`FATAL ${String(e && e.message).split('\n')[0]}`); process.exit(1) })
}
