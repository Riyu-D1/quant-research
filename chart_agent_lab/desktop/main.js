const { app, BrowserWindow, Menu, shell, dialog } = require('electron')
const { spawn } = require('child_process')
const http = require('http')
const net = require('net')
const path = require('path')
const fs = require('fs')

let mainWindow = null
let backendProc = null
let backendExited = false
let backendSpawnError = null
let activePort = null

function getDataDir() {
  const dir = app.getPath('userData')
  fs.mkdirSync(dir, { recursive: true })
  return dir
}

function findFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.unref()
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      const port = typeof addr === 'object' && addr ? addr.port : 8765
      server.close(() => resolve(port))
    })
  })
}

function getLanConfigPath() {
  return path.join(getDataDir(), 'lan-access.json')
}

function isLanAccessEnabled() {
  if (process.env.CHART_LAB_HOST === '0.0.0.0') return true
  try {
    const raw = fs.readFileSync(getLanConfigPath(), 'utf-8')
    return Boolean(JSON.parse(raw).enabled)
  } catch {
    return false
  }
}

function setLanAccessEnabled(enabled) {
  try {
    fs.writeFileSync(getLanConfigPath(), JSON.stringify({ enabled: Boolean(enabled) }, null, 2))
  } catch {
    // ignore write error
  }
}

function getLocalLanIp() {
  const os = require('os')
  const nets = os.networkInterfaces()
  for (const list of Object.values(nets)) {
    for (const addr of list || []) {
      if (addr && addr.family === 'IPv4' && !addr.internal) {
        return addr.address
      }
    }
  }
  return '127.0.0.1'
}

function resolveBackendCommand(port, dataDir) {
  const bindHost = isLanAccessEnabled() ? '0.0.0.0' : '127.0.0.1'
  const env = {
    ...process.env,
    CHART_LAB_DATA_DIR: dataDir,
    CHART_LAB_HOST: bindHost,
    CHART_LAB_PORT: String(port),
  }

  // Packaged app: bundled PyInstaller sidecar in Contents/Resources/bin/chart-lab-backend
  const packagedBin = path.join(process.resourcesPath || '', 'bin', 'chart-lab-backend')
  if (app.isPackaged && fs.existsSync(packagedBin)) {
    return { cmd: packagedBin, args: ['--host', bindHost, '--port', String(port)], env }
  }

  // Local built sidecar inside desktop/bin/chart-lab-backend
  const localBin = path.join(__dirname, 'bin', 'chart-lab-backend')
  if (fs.existsSync(localBin)) {
    return { cmd: localBin, args: ['--host', bindHost, '--port', String(port)], env }
  }

  // Dev fallback: run python uvicorn directly from repo root
  const repoRoot = path.resolve(__dirname, '..', '..')
  const venvPy = path.join(repoRoot, '.venv', 'bin', 'python')
  const py = fs.existsSync(venvPy) ? venvPy : 'python3'
  return {
    cmd: py,
    args: ['-m', 'chart_agent_lab.backend.desktop_entry', '--host', bindHost, '--port', String(port)],
    env: { ...env, PYTHONPATH: repoRoot },
    cwd: repoRoot,
  }
}

function checkHealth(port) {
  return new Promise((resolve) => {
    const req = http.get(`http://127.0.0.1:${port}/api/health`, (res) => {
      res.resume()
      resolve(res.statusCode === 200)
    })
    req.on('error', () => resolve(false))
    req.setTimeout(1200, () => {
      req.destroy()
      resolve(false)
    })
  })
}

async function waitForBackend(port, timeoutMs = 30000) {
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    if (backendSpawnError || backendExited) return false
    if (await checkHealth(port)) return true
    await new Promise((r) => setTimeout(r, 250))
  }
  return false
}

function stopBackend() {
  if (!backendProc) return
  const proc = backendProc
  backendProc = null
  const pid = proc.pid
  try {
    proc.kill('SIGTERM')
    const killTimer = setTimeout(() => {
      try {
        if (pid) process.kill(pid, 'SIGKILL')
      } catch {
        // already exited
      }
    }, 2500)
    killTimer.unref()
  } catch {
    // ignore cleanup errors
  }
}

function buildMenu(dataDir) {
  const template = [
    ...(process.platform === 'darwin'
      ? [
          {
            label: app.name,
            submenu: [
              { role: 'about' },
              { type: 'separator' },
              {
                label: 'Open Data Folder',
                accelerator: 'CmdOrCtrl+Shift+D',
                click: () => shell.openPath(dataDir),
              },
              { type: 'separator' },
              { role: 'hide' },
              { role: 'hideOthers' },
              { role: 'unhide' },
              { type: 'separator' },
              { role: 'quit' },
            ],
          },
        ]
      : []),
    {
      label: 'Edit',
      submenu: [
        { role: 'undo' },
        { role: 'redo' },
        { type: 'separator' },
        { role: 'cut' },
        { role: 'copy' },
        { role: 'paste' },
        { role: 'selectAll' },
      ],
    },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        { role: 'forceReload' },
        { role: 'toggleDevTools' },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
    {
      label: 'Data',
      submenu: [
        {
          label: 'Open Data Folder',
          click: () => shell.openPath(dataDir),
        },
        {
          label: 'Allow LAN / iPhone Access (0.0.0.0)',
          type: 'checkbox',
          checked: isLanAccessEnabled(),
          click: (menuItem) => {
            const next = Boolean(menuItem.checked)
            setLanAccessEnabled(next)
            const ip = getLocalLanIp()
            const port = activePort || 8765
            dialog.showMessageBox({
              type: 'info',
              title: 'LAN / iPhone Access',
              message: next
                ? `LAN access enabled. Restart Chart Agent Lab to bind 0.0.0.0:${port}.`
                : 'LAN access disabled. Restart Chart Agent Lab to return to local-only 127.0.0.1.',
              detail: next
                ? `After restarting, enter http://${ip}:${port} in Settings -> Server URL on your iPhone (same Wi-Fi network).`
                : 'Only this Mac will be able to reach the local paper-trading backend.',
            })
          },
        },
      ],
    },
  ]
  Menu.setApplicationMenu(Menu.buildFromTemplate(template))
}

async function createWindow() {
  const dataDir = getDataDir()
  buildMenu(dataDir)

  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1024,
    minHeight: 700,
    backgroundColor: '#090e18',
    title: 'Chart Agent Lab',
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  mainWindow.webContents.session.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(permission === 'notifications')
  })

  await mainWindow.loadFile(path.join(__dirname, 'loading.html'))

  try {
    activePort = await findFreePort()
    const spec = resolveBackendCommand(activePort, dataDir)
    backendExited = false
    backendSpawnError = null
    backendProc = spawn(spec.cmd, spec.args, {
      env: spec.env,
      cwd: spec.cwd || dataDir,
      stdio: 'ignore',
    })
    backendProc.on('error', (err) => {
      backendSpawnError = err
      backendProc = null
    })
    backendProc.on('exit', () => {
      backendExited = true
      backendProc = null
    })

    const ready = await waitForBackend(activePort, 30000)
    if (!ready) {
      const detail = backendSpawnError
        ? `Failed to spawn backend (${backendSpawnError.message}).`
        : backendExited
          ? `Local backend exited before becoming ready on 127.0.0.1:${activePort}.`
          : `Local backend did not respond on 127.0.0.1:${activePort}/api/health within 30s.`
      dialog.showErrorBox('Chart Agent Lab Backend Error', detail)
      app.quit()
      return
    }
    if (mainWindow && !mainWindow.isDestroyed()) {
      await mainWindow.loadURL(`http://127.0.0.1:${activePort}`)
    }
  } catch (err) {
    dialog.showErrorBox('Startup Error', String(err && err.message ? err.message : err))
    app.quit()
  }

  mainWindow.on('closed', () => {
    mainWindow = null
  })
}

app.setName('ChartAgentLab')
app.whenReady().then(createWindow)

app.on('before-quit', () => {
  stopBackend()
})

app.on('will-quit', () => {
  stopBackend()
})

app.on('window-all-closed', () => {
  stopBackend()
  app.quit()
})

process.on('exit', () => {
  stopBackend()
})
process.on('SIGINT', () => {
  stopBackend()
  process.exit(0)
})
process.on('SIGTERM', () => {
  stopBackend()
  process.exit(0)
})
