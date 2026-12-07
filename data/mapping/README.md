# Ánh xạ loại sản phẩm

- `product_group_map.csv`: ánh xạ StockCode sang ProductGroup, kèm Status và Evidence. File 02 dùng bảng này để gán nhóm, không dựa trên kết quả cộng đồng.
- `source_descriptions.json`: các mô tả gốc theo StockCode để đối chiếu thủ công. Ghi chú kho không được xem là bằng chứng về công năng sản phẩm.

Các biến thể màu sắc và họa tiết có thể dùng chung một loại sản phẩm. Giữ nguyên mã StockCode và giao dịch ban đầu.
Nhãn `verified` được kế thừa từ mapping, không có nghĩa đã được người thứ hai xác minh độc lập.
Các mã chưa rõ công năng giữ nhãn UNRESOLVED; không tự suy đoán để gán loại.

Sau khi sửa mapping, chạy lại file 02 và các notebook phía sau để cập nhật dữ liệu.
