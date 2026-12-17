# Giữ chân khách hàng — Tabler / Ocean Depths

Bản thử hai mục tiêu ILP: **tối đa giá trị ròng kỳ vọng** hoặc **tối đa khách giữ thêm kỳ vọng với tổng giá trị ròng không âm**. Mở bảng so sánh trên trang ngân sách, rồi bấm áp dụng để đổi kế hoạch. Chế độ giữ khách có thể âm riêng từng người, dùng gap chứng nhận tối đa 0,1% được ghi rõ trên UI. Xem `docs/hai-muc-tieu-ilp-demo-06_04.md` ở gốc dự án.

Tra cứu khách hàng và xem kế hoạch ngân sách có vai trò riêng: mở **Khách hàng** từ menu sẽ hiện tất cả khách đủ điều kiện, với bộ lọc đã/chưa được chọn và từng gói. Trang **Phân bổ ngân sách** có phần **Xem nhanh** thu gọn mặc định, tối đa 10 khách; nút **Xem toàn bộ khách được chọn** chuyển sang trang Khách hàng, đặt lại tìm kiếm và lọc đúng nhóm trong kế hoạch. Hai nơi vẫn dùng chung gói và số tiền.

Giao diện Tabler thực, tiếng Việt, chế độ sáng/tối, menu thu gọn và danh sách phân trang. Bản cải tiến `demo-06_04` dùng một kế hoạch ngân sách thống nhất cho tổng quan, danh sách, hồ sơ, phê duyệt và CSV. Backend dùng lại mô hình, công thức và cơ sở dữ liệu nghiệp vụ của dự án.

Kế hoạch ngân sách dùng ILP (SciPy/HiGHS) theo mục tiêu đang chọn. Không còn Greedy. Chỉ áp dụng nghiệm được chứng nhận tối ưu trong sai số số học; hết thời gian giải sẽ báo lỗi, không thay bằng kế hoạch gần đúng. Xem `docs/hai-muc-tieu-ilp-demo-06_04.md` ở gốc dự án.

## Mở bản web

Tại thư mục gốc `D:\Practice MMT\customer-churn-retention`:

```powershell
.\.venv\Scripts\python.exe -X utf8 app-cua-toi/run-web.py --port 8509
```

Mở http://127.0.0.1:8509. Bấm `Ctrl+C` trong terminal để dừng. Bản web không cần npm build: mọi CSS, JavaScript, Plotly và font đã nằm trong `web/`.

## Mở app desktop

```powershell
cd "D:\Practice MMT\customer-churn-retention\app-cua-toi"
npm start
```

Electron tự chạy Python của dự án trên một cổng loopback trống. Đóng app cũng dừng backend do cửa sổ đó tạo. Cần `.venv`, `data/telco_churn.csv` và model trong `artifacts/bundles/`. Nếu khởi tạo lại môi trường Python, chạy `pip install -e .` trong môi trường dự án. Chỉ cần `npm ci` nếu chưa có `node_modules`.

## Cách dùng

1. **Kịch bản kinh tế** ở góc trên: sửa biên lợi nhuận, kỳ hạn, ngân sách, tham số A1–A3; bấm **Áp dụng kịch bản**.
2. **Tổng quan**: xem kế hoạch hiện tại và tải báo cáo. Mở **Phân tích kinh tế mở rộng** để xem hiệu quả theo gói và đối chiếu với phương án tham khảo trước khi áp ngân sách.
3. **Khách hàng**: mặc định 10 người mỗi trang, có thể đổi 25/50; thu gọn cả danh sách hoặc mở hồ sơ từng người. Gói trên thẻ hồ sơ, nút **Duyệt gói A…**, tư vấn cuộc gọi và CSV cùng theo kế hoạch hiện tại. Phương án khác chỉ nằm trong **So sánh các gói**. Phân tích rủi ro và biểu đồ chi tiết có thể mở thêm khi cần. CSV xuất toàn bộ kết quả lọc.
4. **Ngân sách & chiến dịch**: tab **Phân bổ ngân sách** xem kế hoạch, lưu chiến dịch và kiểm tra các kịch bản biên lợi nhuận cùng ngân sách. Tab **Đã lưu** mở lịch sử và xuất CSV; xem lịch sử không đổi trạng thái. Để trống tên chiến dịch để tự đặt theo ngân sách thật và ngày lưu.
5. **Dữ liệu & thiết lập**: **Chọn tệp CSV**, sau đó **Kiểm tra và áp dụng dữ liệu**. App kiểm tra và dự báo trước khi thay dữ liệu đang dùng. Phần lịch sử dự báo cho phép chạy và lưu kết quả theo lô.

Chiến dịch vẫn ở `data/campaigns.db`. Tham số và tệp đã chọn được lưu ở `data/tabler-ui-state.json`; CSV mới ở `data/tabler-uploads/`. Phê duyệt từng khách là trạng thái trong phiên backend, giống thao tác phiên ở bản cũ. Lưu chiến dịch để giữ bản phân bổ lâu dài. Kết quả kinh tế là kỳ vọng theo giả định, chưa phải hiệu quả thực thu.

Nút duyệt không gửi ưu đãi cho khách hàng. Lưu chiến dịch giữ toàn bộ bản phân bổ, đồng thời ghi các mã khách đã duyệt trong phiên vào giả định của bản lưu; việc duyệt không tự loại các khách còn lại khỏi phân bổ. Khi đổi kịch bản, cần mở lại hồ sơ để duyệt đúng gói và phiên bản kế hoạch mới.

## Kiểm tra bản demo-06_04

```powershell
cd "D:\Practice MMT\customer-churn-retention"
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q
```

Bản hai mục tiêu ILP đã qua 116 kiểm thử, gồm đối chiếu vét cạn, lỗi solver và luồng danh sách → hồ sơ → duyệt đúng gói → CSV → snapshot chiến dịch, bảo vệ phiên bản cũ và phân tích độ nhạy giữ nguyên ngân sách. Các test ghi dữ liệu dùng DB tạm.

## Đóng gói Windows

Từ thư mục `app-cua-toi`:

```powershell
npm run check
npm run dist:win
```

Bộ cài: `dist/Giu-chan-khach-hang-Setup-0.1.0.exe`. Bộ cài Electron chưa ký số và **cần thư mục dự án cùng Python hiện tại**. Lần đầu mở, chọn thư mục gốc chứa `app-cua-toi`, `src`, `data`, `artifacts` và `.venv`. Đây chưa phải bộ cài độc lập cho máy mới. App chạy không cần mạng khi Python, thư viện và mô hình đã có.

Tùy chọn: `CHURN_PROJECT_DIR` chỉ định thư mục dự án; `CHURN_PYTHON` chọn Python.

Giấy phép xem `THAM-KHAO.md`. Bản Streamlit cũ vẫn ở `src/churn_retention/dashboard/app.py` để đối chiếu; Electron mặc định mở bản Tabler.
