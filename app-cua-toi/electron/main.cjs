const { app, BrowserWindow, dialog, session, Menu } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const { isProject, findProject, startBackend } = require('./backend.cjs');

let mainWindow;
let backend;
let closing = false;

async function chooseProject() {
  const configFile = path.join(app.getPath('userData'), 'project.json');
  let saved;
  try { saved = JSON.parse(fs.readFileSync(configFile, 'utf8')).project; } catch { /* First start. */ }
  let root = findProject(app.getAppPath(), saved);
  if (!root) {
    const result = await dialog.showOpenDialog({
      title: 'Chọn thư mục dự án customer-churn-retention',
      message: 'Chọn thư mục chứa src, data, artifacts và .venv của dự án hiện có.',
      properties: ['openDirectory'],
    });
    if (result.canceled) return null;
    root = result.filePaths[0];
    if (!isProject(root)) throw new Error('Thư mục này chưa có app-cua-toi/run-web.py. Hãy chọn thư mục dự án gốc.');
    fs.writeFileSync(configFile, JSON.stringify({ project: root }), 'utf8');
  }
  return root;
}

async function launch() {
  const root = await chooseProject();
  if (!root) { app.quit(); return; }
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: 'Ứng dụng', submenu: [{ label: 'Thoát', role: 'quit' }] },
    { label: 'Chỉnh sửa', submenu: [
      { label: 'Hoàn tác', role: 'undo' }, { label: 'Làm lại', role: 'redo' },
      { type: 'separator' }, { label: 'Cắt', role: 'cut' },
      { label: 'Sao chép', role: 'copy' }, { label: 'Dán', role: 'paste' },
      { label: 'Chọn tất cả', role: 'selectAll' },
    ] },
    { label: 'Hiển thị', submenu: [
      { label: 'Tải lại giao diện', role: 'reload' },
      { label: 'Phóng to', role: 'zoomIn' }, { label: 'Thu nhỏ', role: 'zoomOut' },
      { label: 'Kích thước mặc định', role: 'resetZoom' },
      { label: 'Toàn màn hình', role: 'togglefullscreen' },
    ] },
  ]));
  mainWindow = new BrowserWindow({
    width: 1480, height: 960, minWidth: 820, minHeight: 620,
    title: 'Giữ chân khách hàng', backgroundColor: '#ffffff', autoHideMenuBar: true,
    webPreferences: { nodeIntegration: false, contextIsolation: true, sandbox: true, webSecurity: true },
  });
  await mainWindow.loadFile(path.join(__dirname, 'loading.html'));
  let log = '';
  backend = await startBackend(root, (line) => { log = (log + line).slice(-12000); });
  if (closing || mainWindow.isDestroyed()) { backend.child.kill(); return; }
  const origin = new URL(backend.url).origin;
    mainWindow.webContents.setWindowOpenHandler(({ url }) => {
      const target = new URL(url);
      if (target.origin === 'https://mail.google.com' && target.pathname === '/mail/' &&
          target.searchParams.get('view') === 'cm') {
        require('electron').shell.openExternal(url);
      }
      return { action: 'deny' };
    });
  mainWindow.webContents.on('will-navigate', (event, target) => {
    try { if (new URL(target).origin !== origin) event.preventDefault(); } catch { event.preventDefault(); }
  });
  mainWindow.webContents.on('page-title-updated', (event) => { event.preventDefault(); });
  session.defaultSession.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  session.defaultSession.on('will-download', (_event, item, contents) => {
    if (contents !== mainWindow.webContents) { item.cancel(); return; }
    item.setSaveDialogOptions({ title: 'Lưu báo cáo', defaultPath: path.join(app.getPath('downloads'), path.basename(item.getFilename())) });
  });
  backend.child.once('exit', () => {
    if (!closing && mainWindow && !mainWindow.isDestroyed()) {
      dialog.showErrorBox('Giao diện đã dừng', 'Máy chủ Python đã dừng. Đóng và mở lại ứng dụng để thử lại.');
    }
  });
  await mainWindow.loadURL(backend.url);
}

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => { if (mainWindow) { if (mainWindow.isMinimized()) mainWindow.restore(); mainWindow.focus(); } });
  app.whenReady().then(launch).catch((error) => { dialog.showErrorBox('Không mở được ứng dụng', error.message); app.quit(); });
}
app.on('before-quit', () => { closing = true; backend?.child.kill(); });
app.on('window-all-closed', () => { app.quit(); });
