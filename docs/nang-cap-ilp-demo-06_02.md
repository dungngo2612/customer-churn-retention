# Chuyển hoàn toàn sang ILP — demo-06_02

Ngày kiểm tra: 03/12/2026. Nhánh gốc: demo-06_01. Nhánh demo-06_03 của công cụ khác được giữ nguyên; commit ILP đã chuyển sang demo-06_02 rồi kiểm tra và hoàn thiện tại đây.

## Hành vi mới

- Hàm dùng chung `select_actions_under_budget` chạy ILP bằng SciPy/HiGHS. Không có Greedy, nút chọn Greedy hay fallback gần đúng.
- Mỗi cặp khách–gói hợp lệ có giá trị ròng dương là biến nhị phân. Cực đại tổng ΔEV, tổng chi phí kỳ vọng không vượt ngân sách, mỗi khách tối đa một gói. Người không nhận gói trả phí về A0.
- Mọi điểm gọi hàm dùng chung, kể cả luồng cũ, dùng ILP. Web tổng quan, danh sách, hồ sơ, duyệt, CSV, snapshot và độ nhạy thống nhất cùng phân bổ.
- Ma trận thưa; giữ nguyên độ chính xác chi phí đầu vào, không làm tròn đến USD hoặc cent khi giải.
- `mip_rel_gap=0`, giới hạn 30 giây. Chỉ áp dụng khi solver status=0, kiểm tra lại tính nguyên, số biến, không chọn trùng, ngân sách, mục tiêu và gap. Hết thời gian hoặc lỗi thì thông báo lỗi, không giả vờ đã tối ưu.
- Mã thuật toán được đưa vào phiên bản kế hoạch để yêu cầu duyệt/lưu cũ không dùng nhầm. Snapshot mới lưu thông tin thuật toán, gap, mục tiêu và thời gian giải; snapshot cũ không bị sửa.
- Bộ vét cạn giữ làm oracle kiểm thử trên tập rất nhỏ, không là thuật toán dự phòng vận hành.

## Kết quả đo riêng trên dữ liệu nền

Điều kiện: 7.043 hồ sơ, 5.163 khách đủ điều kiện; model `catboost-20261018T130222-seed42`; kỳ hạn 12 tháng; biên lợi nhuận 50%; ngân sách 15.000 USD; gói mặc định.

| Chỉ số | Bản demo-06_01 từ lịch sử Git | ILP |
|---|---:|---:|
| Tổng chi phí kỳ vọng | 15.000,00 | 15.000,00 |
| Giá trị ròng kỳ vọng | 27.503,41 | 29.864,86 |
| ROI | 183,36% | 199,10% |
| Khách được chọn | 1.679 | 1.288 |
| A1 | 111 | 42 |
| A2 | 1.568 | 901 |
| A3 | 0 | 345 |
| Thời gian một lần đo | 0,59 giây | 1,69 giây |

Tăng 2.361,45 USD giá trị ròng kỳ vọng. ILP báo optimal, MIP gap=0. Chi tiết máy đọc được ở `docs/ket-qua-doi-chieu-ilp.json`. Thuật toán cũ chỉ đọc từ Git để đo, không lưu lại trong mã hiện hành. Thời gian phụ thuộc máy/lần chạy, không cam kết luôn dưới một giây.

Tối ưu tổng ΔEV không phải tối ưu ROI hay số người. ROI của ILP không được bảo đảm luôn cao hơn thuật toán khác trên mọi cấu hình. Kết quả là tối ưu của mô hình với sai số số học, không là bảo đảm về lợi nhuận thực tế; các hiệu quả can thiệp vẫn là giả định.

## Xác minh

- 102 kiểm thử qua, 9 cảnh báo thư viện/fixture; `npm run check` qua.
- Đối chiếu ILP với vét cạn trên nhiều ngân sách và mẫu nhỏ; chọn gói có giá trị ròng cao nhất khi đủ tiền; gói miễn phí; chi phí phân số; tập khách rỗng; đầu vào không hữu hạn; solver chưa hội tụ hoặc trả nghiệm không hợp lệ.
- Kiểm tra API thất bại không lưu kịch bản mới, trạng thái cũ phục hồi; danh sách/hồ sơ/duyệt/CSV/snapshot cùng gói.
- Trình duyệt: trang ngân sách demo-06_02 và độ nhạy tải được, không lỗi console. Tệp 1.000 hồ sơ và giả định người dùng vẫn giữ nguyên.

Preview kiểm tra ở `http://127.0.0.1:8508/`. Lệnh chạy từ gốc: `.venv\Scripts\python.exe -X utf8 app-cua-toi/run-web.py --port 8508`.

## Nguồn kỹ thuật

[SciPy milp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html): ràng buộc nguyên, bounds 0–1, giới hạn thời gian, MIP gap và ý nghĩa status. Không gọi status=1 là tối ưu.
