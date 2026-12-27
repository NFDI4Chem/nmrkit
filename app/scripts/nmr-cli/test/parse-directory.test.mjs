import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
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

const parameters = values =>
  ['##TITLE= test', '##JCAMPDX= 5.0', ...Object.entries(values).map(([key, value]) => `##$${key}= ${value}`), '##END=', ''].join('\n')

function writeBruker(folder, files) {
  mkdirSync(join(folder, 'pdata/1'), { recursive: true })
  for (const [name, content] of Object.entries(files)) {
    writeFileSync(join(folder, name), Array.isArray(content) ? Buffer.from(Int32Array.from(content).buffer) : parameters(content))
  }
}

test('an experiment that cannot be read does not keep the others from opening', () => {
  const dir = mkdtempSync(join(tmpdir(), 'nmr-cli-'))
  const acqus = { TD: 256, BF1: 400.1, SFO1: 400.102, SW: 20, SW_h: 8000, NUC1: '<1H>', BYTORDA: 0, DTYPA: 0, DSPFVS: 0, DECIM: 1, GRPDLY: 0, AQ_mod: 3 }
  const processed = { SF: 400.1, OFFSET: 10, SW_p: 8000, BYTORDP: 0, DTYPP: 0, NC_proc: 0 }
  writeBruker(join(dir, '1'), {
    acqus,
    fid: Array.from({ length: 256 }, (_, i) => 1e5 * Math.exp(-i / 60) * Math.cos(i / 3)),
  })
  // a diffusion axis has no nucleus
  writeBruker(join(dir, '2'), {
    acqus: { ...acqus, PARMODE: 1 },
    acqu2s: { ...acqus, TD: 4, NUC1: '<off>' },
    'pdata/1/procs': { ...processed, SI: 16, XDIM: 16 },
    'pdata/1/proc2s': { ...processed, SI: 8, XDIM: 8 },
    'pdata/1/2rr': Array.from({ length: 128 }, (_, i) => i),
  })

  const { sources, spectra } = JSON.parse(execFileSync(process.execPath, [cli, 'parse-spectra', '--dir-path', dir])).nmriumState.data
  const name = basename(dir)
  assert.deepEqual(spectra.map(s => s.selector.files[0]), [`${name}/1/acqus`])
  assert.deepEqual(sources[0].entries.map(e => e.relativePath).sort(), [`${name}/1/acqus`, `${name}/1/fid`])
})
