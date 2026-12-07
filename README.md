# Product co-purchase communities

Phân tích UCI Online Retail bằng mạng đồng mua, Louvain và trực quan hóa.
Mỗi nút là một loại sản phẩm đã gom theo công năng, không phải từng SKU.

## Chạy dự án

1. Dùng Python 3.12 và cài `pip install -r requirements.txt`.
2. Tải [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail), đặt `Online Retail.xlsx` ở thư mục gốc.
3. Chạy notebook theo thứ tự `01` → `06`, với thư mục làm việc là thư mục gốc dự án.
4. Mở `online_retail.pbip`; chỉnh tham số `ProjectRoot` sang đường dẫn dự án trên máy rồi refresh dữ liệu.

| Notebook | Nội dung |
|---|---|
| 01 | Làm sạch giao dịch |
| 02 | Gom loại sản phẩm bằng bảng ánh xạ |
| 03 | Tạo giỏ hàng và chia thời gian 60/20/20 |
| 04 | RQ1: mẫu hình mua sắm và đồng mua |
| 05 | RQ2: tuning, stability và so sánh Greedy–Louvain |
| 06 | RQ3: diễn giải Louvain và đánh giá gợi ý bán chéo |

RQ2 dựng mạng trên train, chọn cấu hình bằng validation rồi refit trên train + validation.
RQ3 nhận Louvain đã chốt; không tuning lại bằng test.

## Tệp được lưu trên Git

- Notebook, script, bảng ánh xạ và định nghĩa Power BI.
- Toàn bộ kết quả trong `outputs`, CSV nguồn Power BI, dữ liệu trung gian và model/cache được tạo lại khi chạy notebook, không đưa lên Git.
- Giữ `Online Retail.xlsx` và bảng ánh xạ khi dọn kết quả. Sau khi xóa đầu ra, khởi động lại kernel và chạy từ file 01 đến 06, rồi refresh Power BI.

Kết quả mang tính thăm dò: giai đoạn test từng được xem trong phân tích trước.
Liên hệ đồng mua và khôi phục giỏ hàng không chứng minh tăng doanh thu bán chéo.
