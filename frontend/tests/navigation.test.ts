import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

test('the existing plate screen is reachable from a visible navigation button', async () => {
  const server = await createServer({ server: { middlewareMode: true }, appType: 'custom' })
  try {
    const { default: App } = await server.ssrLoadModule('/src/App.tsx')
    const html = renderToStaticMarkup(createElement(App))
    assert.match(html, /<button[^>]*class="nav-item[^>]*>[\s\S]*?Plate Recognition<\/button>/)
  } finally {
    await server.close()
  }
})
