// Export the 1.20.1 block-state table for the Python DSL executor (dsl/blocks_1_20_1.json).
// Format: { "<block name>": { "<property>": ["value", ...], ... }, ... }
// Usage: node export-blocks.js ../../dsl/blocks_1_20_1.json
const fs = require('fs')
const mcData = require('minecraft-data')('1.20.1')

const out = {}
for (const b of mcData.blocksArray.slice().sort((a, b) => a.name.localeCompare(b.name))) {
  const props = {}
  for (const s of b.states || []) {
    props[s.name] = s.type === 'bool' ? ['true', 'false'] : s.values.map(String)
  }
  out[b.name] = props
}
fs.writeFileSync(process.argv[2], JSON.stringify(out, null, 0) + '\n')
console.log(`${Object.keys(out).length} blocks -> ${process.argv[2]}`)
