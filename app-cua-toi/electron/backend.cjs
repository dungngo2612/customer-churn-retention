const fs = require('node:fs');
const path = require('node:path');
const net = require('node:net');
const { spawn } = require('node:child_process');

function isProject(root) {
  return fs.existsSync(path.join(root, 'app-cua-toi', 'run-web.py'));
}

function findProject(appPath, savedPath) {
  const candidates = [process.env.CHURN_PROJECT_DIR, savedPath, path.resolve(appPath, '..')];
  return candidates.find((root) => root && isProject(root));
}

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const port = server.address().port;
      server.close((error) => error ? reject(error) : resolve(port));
    });
  });
}

async function startBackend(root, onOutput) {
  const python = process.env.CHURN_PYTHON || path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  if (!fs.existsSync(python)) {
    throw new Error('Chưa tìm thấy Python trong .venv của dự án. Xem hướng dẫn trong app-cua-toi/README.md.');
  }
  const port = await freePort();
  const child = spawn(python, [
    '-X', 'utf8', path.join(root, 'app-cua-toi', 'run-web.py'), '--port', String(port),
  ], {
    cwd: root, windowsHide: true,
    env: { ...process.env, PYTHONUTF8: '1', PYTHONPATH: [path.join(root, 'src'), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let exited = false;
  let launchError;
  child.once('error', (error) => { launchError = error; exited = true; });
  child.once('exit', () => { exited = true; });
  child.stdout.on('data', (chunk) => onOutput(chunk.toString('utf8')));
  child.stderr.on('data', (chunk) => onOutput(chunk.toString('utf8')));
  const url = `http://127.0.0.1:${port}`;
  try {
    const deadline = Date.now() + 60000;
    while (Date.now() < deadline) {
      if (exited) throw launchError || new Error('Máy chủ giao diện đã dừng. Kiểm tra Python và các thư viện trong dự án.');
      try {
        const response = await fetch(`${url}/api/health`, { signal: AbortSignal.timeout(1200) });
        if (response.ok && (await response.text()).trim() === 'ok') return { child, url };
      } catch { /* The local backend is still starting. */ }
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
    throw new Error('Khởi động giao diện quá lâu. Vui lòng kiểm tra môi trường Python.');
  } catch (error) {
    child.kill();
    throw error;
  }
}

module.exports = { isProject, findProject, startBackend };
