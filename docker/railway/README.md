# Demo Nhóm 10

[Trang demo](https://web-production-0891993f.up.railway.app) · [Mã QR](../../docs/QR_Nhom_10.png) · [Quản lý dự án](https://railway.com/project/2a802021-f896-4fd5-8566-44e797d0f69d)

Dịch vụ web dùng một tiến trình và một replica. Từng trình duyệt có một phiên tạm. Tab cùng trình duyệt thường dùng chung cookie. Sau 60 phút không gọi API hoặc khi máy chủ khởi động lại, phiên có thể mất. Chỉ dùng dữ liệu mẫu và ghi chú giả lập. Không nhập thông tin thật.

Không đưa .env, mật khẩu Gmail, kho dữ liệu cục bộ hay tệp riêng lên Railway. Chế độ demo chặn SMTP và tác vụ nền. Mỗi phiên có thể nhập CSV Telco giả lập tối đa 1 MB và 1.000 hồ sơ, tải mẫu 100 hồ sơ và khôi phục bộ gốc. Quản trị viên dùng PIN và [Gmail API](GMAIL.md). Chỉ chia sẻ link với lớp. Giới hạn 40 phiên đang hoạt động. Gói Railway giới hạn tài nguyên, không bảo đảm 40 người thao tác đồng thời.

## Cập nhật thủ công từ PowerShell tại gốc dự án

Đưa các tệp mã mới cần dùng vào Git trước khi đóng gói. Kiểm tra tệp trong thư mục tạm trước khi tải lên.

```powershell
$stage = .\.venv\Scripts\python.exe docker/railway/prepare.py
if ($LASTEXITCODE -ne 0) { throw "Đóng gói thất bại" }
Push-Location -LiteralPath $stage
try {
  npx --yes @railway/cli@5.90.4 link --project 2a802021-f896-4fd5-8566-44e797d0f69d --environment production --service web
  if ($LASTEXITCODE -ne 0) { throw "Không liên kết được dự án" }
  npx --yes @railway/cli@5.90.4 up --service web --detach
} finally { Pop-Location }
```

Giữ PORT=8080 khớp với cổng tên miền. Kiểm tra /api/health và /api/overview sau khi cập nhật. Khi Railway ngừng đọc railway.toml, thiết lập kiểm tra sức khỏe /api/health trong trang dịch vụ. Máy cá nhân vẫn dùng app-cua-toi/run-web.py riêng.
