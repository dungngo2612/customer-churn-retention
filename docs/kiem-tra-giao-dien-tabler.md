# Kiểm tra giao diện Tabler và số liệu

## Cập nhật demo-06_01 — 03/12/2026

- Nhánh `demo-06_01` tách từ mốc `9acac29` của `demo-06`. Bản demo-06 được giữ để so sánh.
- Tổng quan, danh sách khách, hồ sơ, tư vấn, nút duyệt và CSV đều dùng phương án đã phân bổ trong ngân sách. Khuyến nghị tốt nhất khi xét riêng một khách chỉ còn ở phần so sánh mở rộng.
- Duyệt phải gửi đúng mã gói và phiên bản đang xem. Backend từ chối gói khác với phân bổ, kế hoạch cũ hoặc khách chưa được chọn gói trả phí. Phê duyệt không gửi ưu đãi ra ngoài và không thay thuật toán phân bổ.
- Bỏ thuật ngữ Local TreeSHAP khỏi nhận xét chính; giữ bảng đóng góp và biểu đồ giải thích trong phần mở rộng. Thêm biểu đồ so sánh giá trị ròng từng gói trong hồ sơ.
- Gộp điều hướng chiến dịch thành một mục sidebar, có hai tab Phân bổ ngân sách / Đã lưu. Bổ sung nhãn phiên bản trong giao diện và nút chọn CSV bằng tiếng Việt.
- Độ nhạy hiện tính lại phân bổ ở từng biên lợi nhuận với cùng ngân sách, kỳ hạn và tham số gói. Mức đang áp dụng được đánh dấu, không đổi kịch bản thật khi xem. Có biểu đồ chi phí / giá trị ròng và cơ cấu gói mở rộng.
- Khôi phục biểu đồ hiệu quả gói trong phân tích kinh tế mở rộng; độ quan trọng mô hình nằm trong mục thu gọn. Công thức kinh tế và thuật toán tham lam của dự án giữ nguyên.
- Kiểm thử: **83 test qua**, kiểm tra cú pháp JavaScript qua. Test mới đối chiếu danh sách, hồ sơ, lời tư vấn, mã gói phê duyệt, CSV và snapshot trên cùng một kế hoạch; test lưu/xuất dùng DB tạm. Đã xem trực tiếp hồ sơ, biểu đồ rủi ro, so sánh gói, độ nhạy, điều hướng lịch sử và giao diện nhập dữ liệu sáng/tối.

Các phần dưới ghi lại kiểm tra mốc demo-06 ban đầu; số liệu mặc định ở đó không thay thế dữ liệu CSV hoặc kịch bản người dùng đang chọn.

Ngày: 02/12/2026. Nhánh làm việc: `demo-06`.

## Phạm vi thay đổi

- Giao diện mới: `app-cua-toi/web/`, Tabler Core 1.7.5, bảng màu Ocean Depths, font Inter cục bộ.
- API trình bày: `src/churn_retention/entrypoints/tabler/`, gọi lại mô hình và các use case hiện có.
- Electron khởi động API này thay cho Streamlit. Bản Streamlit cũ được giữ để đối chiếu.
- Không huấn luyện lại mô hình, không thay quy tắc chọn gói A0–A3 hoặc thuật toán phân bổ ngân sách.

## Các bình luận đã xử lý

1. **Nhãn tiền bị che, trông như “18$”**: biểu đồ không đặt số tiền âm sát nhãn dài nữa. Giá trị tiền đầy đủ nằm trong vùng riêng bên dưới; hover có số chính xác.
2. **Thu menu nhưng nội dung không rộng ra**: sidebar 248 px thu thành 76 px; vùng nội dung dùng cùng biến chiều rộng và biểu đồ tự resize. Màn hình nhỏ dùng menu trượt.
3. **Màu biểu đồ thiếu đồng bộ**: A0 xám, A1 teal, A2 xanh lam dịu, A3 seafoam; cùng mã màu cho bảng, chú thích và biểu đồ. Bỏ bảng màu nâu/hồng trước đây.
4. **Lưu một lần thấy nhiều chiến dịch**: DB ban đầu có 5 chiến dịch, gồm một bản ngày 02/12 và bốn bản cũ tháng 10. Giữ nguyên lịch sử. Bản mới có bảng lịch sử riêng, ngày/ngân sách rõ và dấu “Vừa lưu”. Nút lưu khóa trong khi gửi; UUID yêu cầu giúp gửi lại không sinh thêm bản trùng.
5. **Trạng thái EXPORTED sai thời điểm**: chuẩn bị hoặc xem CSV không đổi trạng thái. Chỉ yêu cầu xuất rõ ràng mới ghi nhận đã xuất. Sửa cả callback download ở Streamlit cũ.
6. **Dark mode**: lưu lựa chọn sáng/tối; đổi nền, chữ, bảng, form và Plotly. Có tên truy cập cho nút chỉ có icon.
7. **Danh sách dài**: mặc định 10 khách/trang, chọn 25 hoặc 50; nút thu/mở cả danh sách; mở hồ sơ từng khách trong ngăn bên phải. CSV xuất toàn bộ kết quả đã lọc. Bộ lọc và trang được đồng bộ lên URL.

## Công thức và diễn giải

Giữ nguyên:

```text
V = MonthlyCharges × H × margin
C = contact_cost + u × offer_cost
r = u × e
B = p × r × V
ΔEV = B − C
ROI = ΔEV / C
p_sau = p × (1 − r)
p_hòa_vốn = C / (r × V)
```

- Kiểm tra độc lập: p = 0,8; cước = 70 USD; H = 12; margin = 0,5; A3 có c = 3, f = 40, u = 0,4, e = 0,5. V = 420; C = 19; B = 67,2; ΔEV = 48,2 USD.
- ROI khi C = 0 là không xác định, trả `null` và hiển thị dấu gạch; không đổi thành 0 hoặc vô cực.
- Tách rõ kết quả chưa giới hạn ngân sách và kết quả phân bổ trong ngân sách. Hồ sơ cho thấy cả đề xuất cá nhân và gói được chọn trong ngân sách.
- Độ nhạy theo biên lợi nhuận thuộc phương án chưa giới hạn ngân sách, có nhãn giải thích ngay cạnh bảng.
- “Giá trị ròng kỳ vọng” và “lợi ích gộp kỳ vọng” là kết quả mô phỏng. Chưa phải lợi nhuận thực thu, doanh thu thực giữ lại hoặc CLV đã đo.
- A0 trong phân bổ có thể do hết ngân sách; không tự kết luận khách có rủi ro thấp.
- SHAP thể hiện đóng góp vào điểm mô hình; không chuyển trực tiếp thành phần trăm xác suất hoặc kết luận nhân quả.
- Thuật toán ngân sách là tham lam theo ΔEV/C; không bảo đảm nghiệm tối ưu toàn cục. Giữ nguyên cách tính của dự án.

Đối chiếu dữ liệu thật ở mặc định m = 50%, H = 12, ngân sách = 15.000 USD:

| Chỉ số | Chưa giới hạn ngân sách | Trong ngân sách |
|---|---:|---:|
| Tổng hồ sơ | 7.043 | 7.043 |
| Đủ điều kiện | 5.163 | 5.163 |
| Khách can thiệp | 1.756 | 1.679 |
| Chi phí kỳ vọng (USD) | 23.184,00 | 15.000,00 |
| Lợi ích gộp kỳ vọng (USD) | 55.183,19 | 42.503,41 |
| Giá trị ròng kỳ vọng (USD) | 31.999,19 | 27.503,41 |

Số liệu này thay đổi khi người dùng áp dụng kịch bản hoặc CSV khác.

## Dữ liệu, chữ và kiểm thử

- CSV mới phải dự báo thành công trước khi thay tệp đang dùng. Không tự đổi chuỗi tổng cước sai thành 0. Trường hợp tổng cước trống ở khách mới tenure = 0 vẫn được xử lý theo dữ liệu Telco hiện có.
- Font Inter chứa đủ 74 ký tự đại diện cho chữ và dấu tiếng Việt được kiểm tra qua bảng cmap; mã nguồn giao diện đọc được UTF-8 và không có ký tự thay thế U+FFFD.
- Tài nguyên font, CSS, JavaScript và biểu đồ được lưu cục bộ. Không dùng ApexCharts; giữ giấy phép MIT Tabler/Plotly và OFL Inter.
- `npm run check`: qua.
- `python -m pytest tests -q`: **80 qua**. Có cảnh báo thư viện và tên model trong fixture, không có test thất bại.
- Khôi phục interface `modules/scoring/ports.py` mà test model cũ đang import thiếu; escape đường dẫn Windows trong regex kiểm tra thông báo lỗi của test. Không thay kết quả mô hình để làm test qua.
- Test API dùng SQLite và thư mục tạm cho mọi thao tác lưu, upload, phê duyệt và xuất. Kiểm tra thủ công đã mở dữ liệu thật, dark/light, sidebar, danh sách thu/mở, hồ sơ, form giả định và độ nhạy. Không cần tạo chiến dịch thử vào DB người dùng để kiểm tra.

## Giới hạn vận hành

- Phê duyệt từng khách vẫn thuộc phiên backend; lưu chiến dịch là cách giữ snapshot phân bổ lâu dài.
- Bộ cài Windows hiện là Electron dùng cùng thư mục dự án, Python và mô hình đã có. Chưa phải bộ cài độc lập cho máy Windows mới.
- Kiểm thử không chứng minh giả định hiệu quả ưu đãi là chính xác ngoài thực tế; cần dữ liệu kết quả can thiệp để hiệu chỉnh các tham số u và e.
