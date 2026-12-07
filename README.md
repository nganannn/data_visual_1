# Product Co-purchase Communities

**Investigating Product Co-purchase Communities Using Louvain Community Detection and Visual Analytics on the UCI Online Retail Dataset**

Phân tích mẫu hình mua sắm, phát hiện cộng đồng sản phẩm và tìm cơ hội bán chéo bằng mạng đồng mua, Louvain và Power BI. Các SKU cùng dòng sản phẩm được gom bằng bảng ánh xạ; mỗi nút trong mạng đại diện cho một loại sản phẩm.

## Câu hỏi nghiên cứu

- **RQ1:** Các mẫu hình mua sắm và quan hệ đồng mua nổi bật là gì?
- **RQ2:** Louvain phát hiện cộng đồng sản phẩm như thế nào, và cho kết quả ra sao khi so sánh với Greedy Modularity?
- **RQ3:** Có thể diễn giải cấu trúc cộng đồng để xác định sản phẩm chủ chốt và cơ hội bán chéo như thế nào?

## Chạy dự án

Sử dụng Python 3.12. Tại thư mục gốc dự án, tạo môi trường và cài thư viện:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

1. Chọn kernel của `.venv` trong VS Code hoặc Jupyter.
2. Tải [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail), đặt `Online Retail.xlsx` ở thư mục gốc.
3. Chạy notebook theo thứ tự `01` → `06`, với thư mục làm việc là thư mục gốc dự án.
4. Mở `online_retail.pbip`; chỉnh tham số `ProjectRoot` sang đường dẫn dự án trên máy rồi refresh dữ liệu.

| Notebook                              | Nội dung                                                         |
| ------------------------------------- | ----------------------------------------------------------------- |
| `01_data_preprocessing.ipynb`       | Làm sạch giao dịch; xuất dữ liệu profiling cho Power BI     |
| `02_manual_product_groups.ipynb`    | Ánh xạ SKU về loại sản phẩm; kiểm tra kết quả gom nhóm  |
| `03_louvain_data_preparation.ipynb` | Tạo giỏ hàng, mạng đồng mua và chia thời gian 60/20/20    |
| `04_rq1_analysis.ipynb`             | Mẫu hình mua sắm và quan hệ đồng mua                       |
| `05_rq2_benchmark_tuning.ipynb`     | Tuning, độ ổn định và so sánh Greedy–Louvain              |
| `06_cross_selling_evaluation.ipynb` | Diễn giải Louvain đã chọn và đánh giá gợi ý bán chéo |

## Quy trình mô hình

Hóa đơn được chia theo thời gian: **60% train – 20% validation – 20% test**. Một hóa đơn chỉ thuộc một tập.

Notebook 05 thử **15 cấu hình**: ngưỡng đồng mua `T ∈ {1, 2, 5, 10, 20}` kết hợp với ba trọng số **CoCount, Jaccard, Lift**. Hai thuật toán dùng resolution bằng `1`. Độ ổn định được kiểm tra bằng 20 seed Louvain và 10 mẫu chứa 80% hóa đơn train.

Cấu hình chung được chọn bằng cách tối đa hóa giá trị nhỏ hơn giữa Recall@10 trên validation của hai thuật toán với gợi ý Round-Robin. Modularity, Data ARI, Seed ARI, số cộng đồng, kích thước cộng đồng và tỷ lệ singleton được dùng để phân tích kết quả.

Sau khi chốt cấu hình, hai thuật toán được chạy lại trên **train + validation**. Notebook 06 nhận phân hoạch **Louvain** này để xác định sản phẩm chủ chốt, minh họa các cặp bán chéo tiềm năng và đánh giá trên test. Test không được dùng để chọn cấu hình.

## Thư mục chính

| Đường dẫn                                               | Nội dung                                                     |
| ----------------------------------------------------------- | ------------------------------------------------------------- |
| `data/mapping/`                                           | Bảng ánh xạ sản phẩm và thông tin nguồn               |
| `scripts/`                                                | Xử lý mạng, chia thời gian, benchmark và trực quan hóa |
| `data/processed/`                                         | Dữ liệu trung gian và thông tin chia thời gian           |
| `data/powerbi_diagnostics/`, `data/powerbi_rq1/`        | CSV nguồn cho Power BI                                       |
| `outputs/rq1/`, `outputs/rq2/`, `outputs/rq3/`        | Hình kết quả định dạng PNG                              |
| `outputs/rq2_temporal/`                                   | Bảng benchmark, cấu hình và mô hình chuyển sang RQ3    |
| `outputs/rq3_cross_selling/`                              | Bảng đánh giá bán chéo                                  |
| `online_retail.Report/`, `online_retail.SemanticModel/` | Định nghĩa báo cáo và mô hình Power BI                |

## Giới hạn diễn giải

Kết quả mang tính thăm dò: giai đoạn test từng được xem trong phân tích trước.
Liên hệ đồng mua và khôi phục giỏ hàng không chứng minh tăng doanh thu bán chéo.
