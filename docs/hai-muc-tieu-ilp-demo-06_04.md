# Hai chế độ ILP — demo-06_04

Nhánh thử tách từ demo-06_02; giữ nguyên các nhánh trước. Không có Greedy.

## Hai mục tiêu

| Chế độ | Hàm mục tiêu | Giới hạn |
|---|---|---|
| Lợi nhuận (`profit`, mặc định) | Cực đại tổng ΔEV | Ngân sách, điều kiện gói, mỗi khách tối đa một gói |
| Giữ khách (`retention`) | Cực đại tổng q = Σ(p trước − p sau) = Σ(p×u×e) | Các giới hạn trên và tổng ΔEV ≥ 0 |

Số người được chăm sóc là số người có gói A1–A3. Số khách giữ thêm kỳ vọng q là tổng mức giảm xác suất, có thể là số thập phân. Ví dụ giảm 10 điểm phần trăm cho 100 người tương ứng 10 khách giữ thêm kỳ vọng, không phải chứng minh đã giữ thành công 100 người.

Chế độ giữ khách xét cả gói có ΔEV âm cho riêng một người, nếu lợi ích của những người khác bù được để tổng kế hoạch không âm. Vì vậy không thể lọc tất cả gói âm trước khi giải như ở chế độ profit. UI thể hiện khoản âm và giải thích trong hồ sơ. Các hiệu quả u/e vẫn là giả định, không phải tác động nhân quả đã đo.

## Chứng nhận và thời gian

- Cả hai dùng biến nhị phân và ma trận thưa SciPy/HiGHS; không làm tròn chi phí trước khi giải.
- Profit yêu cầu MIP gap=0 (trong sai số số học).
- Retention chấp nhận gap tương đối tối đa 0,001 = 0,1%, giới hạn 30 giây. Ràng buộc tổng giá trị ròng khiến chứng minh gap=0 trên dữ liệu lớn có thể chậm. UI ghi rõ gap thực tế và phân biệt chứng nhận sai số với nghiệm gap=0, không khẳng định chính xác tuyệt đối khi gap>0.
- Solver chưa hội tụ trong ngưỡng, timeout hoặc nghiệm vi phạm ràng buộc thì không áp dụng. Kiểm tra lại tính nguyên, ngân sách, không trùng khách, tổng ΔEV và giá trị mục tiêu.
- Cùng điểm mục tiêu có thể có nhiều kế hoạch; không thêm một mục tiêu phụ ngầm. Nhiều khách được chăm sóc hơn không phải bảo đảm của mục tiêu q.

## Cách dùng

1. Mở trang **Ngân sách & chiến dịch**.
2. Mở **So sánh hai chế độ ILP**. Hai cột dùng cùng CSV, model, ngân sách và tham số gói.
3. Xem chi phí, tổng ΔEV, ROI, số người được chăm sóc, q, cơ cấu A1/A2/A3 và chứng nhận.
4. Chỉ bấm **Áp dụng chế độ này** khi muốn chuyển kế hoạch. Xem so sánh không tự lưu, duyệt hay đổi chế độ.
5. Có thể chọn mục tiêu trong **Kịch bản kinh tế**. Nó được lưu cùng kịch bản và dùng tiếp khi mở lại.
6. Danh sách, hồ sơ, duyệt, CSV và độ nhạy theo chế độ đang áp dụng. Phiên bản kế hoạch đổi khi mục tiêu đổi; duyệt/lưu bằng phiên bản cũ bị từ chối.
7. Snapshot giữ mục tiêu và q. CSV thêm `optimization_objective` và `expected_retained`; dữ liệu lịch sử cũ vẫn đọc được, mặc định mục tiêu profit.

Báo cáo tham khảo không trần ngân sách vẫn là xét riêng theo giá trị ròng; nhãn được ghi tách với kế hoạch ILP đang dùng.

## Ví dụ thực nghiệm

Đo đọc dữ liệu đang chọn tại thời điểm phát triển: telco_churn.csv, 7.043 hồ sơ, 5.163 người đủ điều kiện, ngân sách 15.000 USD, biên lợi nhuận 25%, kỳ hạn 12 tháng, tham số gói mặc định.

| Chỉ số | Profit | Retention |
|---|---:|---:|
| Chi phí | 10.934 USD | 14.996 USD |
| Giá trị ròng kỳ vọng | 7.885,23 USD | 6.311,66 USD |
| ROI kỳ vọng | 72,12% | 42,09% |
| Khách được chăm sóc | 1.061 | 1.451 |
| Khách giữ thêm kỳ vọng | 73,844 | 93,910 |
| A1 / A2 / A3 | 5 / 917 / 139 | 3 / 1.254 / 194 |
| MIP gap | 0 | khoảng 0,01525% |
| Thời gian một lần đo | 0,35 giây | 9,78 giây |

Thời gian và tổ hợp khi hòa có thể thay đổi theo máy/lần chạy. Đây là số mô phỏng, không phải hiệu quả chiến dịch đã triển khai. Không thay CSV/ngân sách để tạo bảng này: phép đo dùng cùng dữ liệu đang chọn nhưng không ghi trạng thái.

## Kiểm chứng

- Oracle vét cạn độc lập cho cả hai mục tiêu trên nhiều mức ngân sách.
- Trường hợp giữ khách dùng gói âm riêng lẻ nhưng tổng kế hoạch dương; mọi gói âm thì về A0; gói miễn phí; tập rỗng; ngân sách 0/lẻ.
- Metadata phân biệt optimal/within_gap; gap không được chấp nhận ở chế độ profit khi vượt yêu cầu.
- API so sánh thuần đọc, lưu mục tiêu, thay version, chặn duyệt cũ, CSV/báo cáo/snapshot khớp kế hoạch.

Chạy `python -m pytest tests -q` trong .venv và `npm run check` trong app-cua-toi. Preview thử: http://127.0.0.1:8509/ .
