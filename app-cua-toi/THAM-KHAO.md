# Nguồn giao diện và tài nguyên

- **Tabler Core 1.7.5** lấy từ gói npm chính thức `@tabler/core`. CSS và JavaScript phân phối tại `web/vendor/tabler/dist/`.
- Tabler: MIT, © 2018–2026 The Tabler Authors. Giữ `web/vendor/tabler/LICENSE` khi phân phối. Nguồn: https://github.com/tabler/tabler.
- Bảng màu **Ocean Depths**, tham khảo skill `theme-factory`: navy `#1a2332`, teal `#2d8b8b`, seafoam `#a8dadc`, cream `#f1faee`. Màu phụ điều chỉnh cho tương phản sáng/tối.
- **Inter** có đủ tiếng Việt, lưu cục bộ ở `web/fonts/Inter.ttf`, SIL Open Font License 1.1 tại `web/fonts/Inter-OFL.txt`. Nguồn: https://github.com/google/fonts/tree/main/ofl/inter.
- **Plotly.js**, xuất từ thư viện Plotly của môi trường Python; MIT, giấy phép tại `web/vendor/plotly/LICENSE.txt`. Không dùng ApexCharts.
- SVG trong `web/app.js` và logo `web/mark.svg` được viết cho dự án.
- Mọi tài nguyên giao diện lưu trên máy, không gọi CDN hay dịch vụ ngoài khi mở app.
- Mẫu Tabler gốc giữ riêng tại `../edu-tabler/goc/`, cùng giấy phép. Frappe Books từng được tham khảo trước đây; không chép mã hoặc tài nguyên Frappe vào giao diện Tabler.
- Backend dùng lại các mô-đun CatBoost, SHAP, kinh tế A0–A3, phân bổ, tư vấn CSKH, chiến dịch và hàng đợi của dự án. FastAPI là lớp trình bày.
