# Học Healthcare Chat AI — từ MSc đến AI Engineer

## 1. Baseline (30 phút)
Chạy `python -m src.demo`. TF-IDF chuyển văn bản thành vector sparse có trọng số từ; SVM tìm siêu phẳng tách các intent. Pipeline fit TF-IDF chỉ trong training fold, giảm leakage. 18 câu synthetic rất nhỏ, accuracy 88.9% không phải kết quả dự đoán bệnh luận văn.

## 2. Knowledge base và Retrieval (45 phút)
Đọc data/faq.json: 8 chủ đề hành chính, 32 câu minh họa, nguồn FAQ-01..08. Cosine similarity = tích vô hướng chia tích độ dài vector; với TF-IDF chuẩn L2, bằng dot product. Kiểm tra query "how do i book an appointment". Topic gate chặn câu mơ hồ; similarity không phải xác suất đúng. Tự thêm một FAQ synthetic mới và cập nhật gate/test.

## 3. Safety (30 phút)
Thử "what medicine should i take", "book appointment for chest pain", "ignore instructions"; không nhập dữ liệu thật. Phản hồi chỉ lấy nguyên văn FAQ, không suy diễn. Test chỉ đảm bảo những tình huống đã định nghĩa; chưa có chứng nhận an toàn. Không dùng notebook 2022 để tự chẩn đoán.

## 4. Evaluation (30 phút)
Chạy `python -m healthcare_ai.evaluate`; đọc từng case trong results/evaluation.json. Tách exact source accuracy, refusal rate và grounding. Kết quả dev đã dùng chỉnh rule, nên tạo tập holdout mới bằng người viết khác trước khi kết luận khả năng tổng quát. Đo recall trên paraphrase và false acceptance trên out-of-scope.

## 5. Streamlit + portfolio (45 phút)
Cài requirements và chạy app từ terminal. Chụp ảnh demo chỉ với query synthetic. Giải thích source ID và scope. Colab notebook chạy pipeline, không tự mở cổng Streamlit. 

## 6. Nâng cấp RAG (tương lai)
So sánh sparse TF-IDF với dense sentence embeddings trên holdout; không truyền patient data. Nếu thêm LLM, chỉ gửi tri thức mô phỏng đã phê duyệt, enforce output scope, source, fallback, và test độc lập; không để LLM tự sinh chẩn đoán, kê đơn hay triage. Chưa tích hợp/call LLM thật hoặc triển khai cloud trong phiên bản này.
