import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const cli = join(dirname(fileURLToPath(import.meta.url)), '..', 'build', 'index.js')
const jcamp = `##TITLE= test
##JCAMP-DX= 5.00
##DATA TYPE= NMR SPECTRUM
##DATA CLASS= XYDATA
##ORIGIN= test
##OWNER= test
##.OBSERVE FREQUENCY= 400
##.OBSERVE NUCLEUS= ^1H
##XUNITS= HZ
##YUNITS= ARBITRARY UNITS
##XFACTOR= 1
##YFACTOR= 1
##FIRSTX= 4000
##LASTX= 0
##NPOINTS= 5
##XYDATA= (X++(Y..Y))
4000 1 2 9 2 1
##END=
`

test('a local directory is described by its files unless raw data is asked for', () => {
  const dir = mkdtempSync(join(tmpdir(), 'nmr-cli-'))
  try {
    writeFileSync(join(dir, '1.jdx'), jcamp)
    const parse = (...options) =>
      JSON.parse(execFileSync(process.execPath, [cli, 'parse-spectra', ...options, '--dir-path', dir])).nmriumState.data

    const linked = parse()
    const file = `${basename(dir)}/1.jdx`
    assert.equal(linked.sources.length, 1)
    assert.deepEqual(linked.sources[0].entries, [{ relativePath: file }])
    assert.equal(linked.spectra[0].selector.root, linked.sources[0].id)
    assert.deepEqual(linked.spectra[0].selector.files, [file])
    assert.equal(linked.spectra[0].data, undefined)

    const { x } = parse('--raw-data').spectra[0].data
    assert.equal(Object.keys(x).length, 5) // typed arrays are written as objects
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
