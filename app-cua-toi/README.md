# Giữ chân khách hàng — Tabler / Ocean Depths

Giao diện Tabler thực, tiếng Việt, chế độ sáng/tối, menu thu gọn và danh sách phân trang. Backend dùng lại mô hình, công thức và cơ sở dữ liệu nghiệp vụ của dự án.

## Mở bản web

Tại thư mục gốc `D:\Practice MMT\customer-churn-retention`:

```powershell
.\.venv\Scripts\python.exe -X utf8 app-cua-toi/run-web.py --port 8507
```

Mở http://127.0.0.1:8507. Bấm `Ctrl+C` trong terminal để dừng. Bản web không cần npm build: mọi CSS, JavaScript, Plotly và font đã nằm trong `web/`.

## Mở app desktop

```powershell
cd "D:\Practice MMT\customer-churn-retention\app-cua-toi"
npm start
```

Electron tự chạy Python của dự án trên một cổng loopback trống. Đóng app cũng dừng backend do cửa sổ đó tạo. Cần `.venv`, `data/telco_churn.csv` và model trong `artifacts/bundles/`. Nếu khởi tạo lại môi trường Python, chạy `pip install -e .` trong môi trường dự án. Chỉ cần `npm ci` nếu chưa có `node_modules`.

## Cách dùng

1. **Kịch bản kinh tế** ở góc trên: sửa biên lợi nhuận, kỳ hạn, ngân sách, tham số A1–A3; bấm **Áp dụng kịch bản**.
2. **Tổng quan**: đổi giữa chưa giới hạn ngân sách và trong ngân sách; tải báo cáo theo đúng phạm vi đang chọn.
3. **Khách hàng**: mặc định 10 người mỗi trang, có thể đổi 25/50; thu gọn cả danh sách hoặc mở hồ sơ từng người. CSV xuất toàn bộ kết quả lọc.
4. **Ngân sách & chiến dịch**: xem phân bổ, độ nhạy, lưu chiến dịch. Để trống tên để tự đặt theo ngân sách thật và ngày lưu.
5. **Chiến dịch đã lưu**: xem lịch sử không đổi trạng thái; chỉ bấm xuất mới ghi nhận **Đã xuất CSV**.
6. **Dữ liệu & thiết lập**: kiểm tra và dùng CSV mới, chạy dự báo theo lô.

Chiến dịch vẫn ở `data/campaigns.db`. Tham số và tệp đã chọn được lưu ở `data/tabler-ui-state.json`; CSV mới ở `data/tabler-uploads/`. Phê duyệt từng khách là trạng thái trong phiên backend, giống thao tác phiên ở bản cũ. Lưu chiến dịch để giữ bản phân bổ lâu dài. Kết quả kinh tế là kỳ vọng theo giả định, chưa phải hiệu quả thực thu.

## Đóng gói Windows

Từ thư mục `app-cua-toi`:

```powershell
npm run check
npm run dist:win
```

Bộ cài: `dist/Giu-chan-khach-hang-Setup-0.1.0.exe`. Bộ cài Electron chưa ký số và **cần thư mục dự án cùng Python hiện tại**. Lần đầu mở, chọn thư mục gốc chứa `app-cua-toi`, `src`, `data`, `artifacts` và `.venv`. Đây chưa phải bộ cài độc lập cho máy mới. App chạy không cần mạng khi Python, thư viện và mô hình đã có.

Tùy chọn: `CHURN_PROJECT_DIR` chỉ định thư mục dự án; `CHURN_PYTHON` chọn Python.

Giấy phép xem `THAM-KHAO.md`. Bản Streamlit cũ vẫn ở `src/churn_retention/dashboard/app.py` để đối chiếu; Electron mặc định mở bản Tabler.
