// Patches upstream prismarine-viewer bugs in node_modules. Runs automatically after `npm install` (postinstall).
//
// 1. models.js skips any block whose name *contains* "air", which also drops every "st-air-s" block.
//    Fix: exact match on the real air blocks.
// 2. worker.js checks whether a section exists with chunk.sections[y / 16], ignoring that 1.18+ worlds start at
//    y = -64. It then looks 64 blocks too low and skips meshing real sections whose lower twin is empty
//    (missing chunks in renders). Fix: offset by the chunk's minY.
const fs = require('fs')

const PATCHES = [
  {
    file: 'prismarine-viewer/viewer/lib/models',
    bad: "if (block.name.includes('air')) return []",
    good: "if (block.name === 'air' || block.name === 'cave_air' || block.name === 'void_air') return []"
  },
  {
    file: 'prismarine-viewer/viewer/lib/worker',
    bad: 'chunk.sections[Math.floor(y / 16)]',
    good: 'chunk.sections[Math.floor((y - (chunk.minY || 0)) / 16)]'
  }
]

let failed = false
for (const { file, bad, good } of PATCHES) {
  const path = require.resolve(file)
  const src = fs.readFileSync(path, 'utf8')
  if (src.includes(bad)) {
    fs.writeFileSync(path, src.split(bad).join(good))
    console.log(`patched ${file}`)
  } else if (src.includes(good)) {
    console.log(`${file} already patched`)
  } else {
    console.error(`patch-viewer: expected code not found in ${file}; prismarine-viewer changed, check manually`)
    failed = true
  }
}
if (failed) process.exit(1)
