# Presentation script — 5-minute progress update

Deck: `Progress_Update_5min.pptx` (6 slides). Total ≈ 5 minutes at a normal pace.

| Slide | Content | Time |
|---|---|---|
| 1 | Title | ≈ 10 s |
| 2 | Why it matters, the task and the benchmark | ≈ 80 s |
| 3 | Approach | ≈ 75 s |
| 4 | Results | ≈ 75 s |
| 5 | What we learned and next steps | ≈ 60 s |
| 6 | Thank you | ≈ 5 s |

The full script runs ≈ 5 min 10 s. If long, shorten the research-gap sentence on slide 2 (≈ 15 s).

---

## Slide 1 — Title (≈ 10 s)

Em chào thầy và các bạn. Hôm nay em xin cập nhật nhanh tiến độ đồ án Web Mining của em: truy hồi câu review theo ràng buộc khía cạnh – cảm xúc.

## Slide 2 — Why it matters, the task and the benchmark (≈ 80 s)

**Motivation (top row of the slide).** Trước hết là động lực. Khi chọn một nhà hàng hay một chiếc laptop, mình thường đọc review, nhưng mỗi nơi có hàng trăm review, và người đọc thường chỉ quan tâm vài khía cạnh cụ thể: ví dụ đi ăn với khách quan trọng thì cần biết phục vụ có tốt không, chứ không chỉ đồ ăn có ngon không.

Khó ở chỗ review thường **lẫn lộn**: cùng một câu có thể khen khía cạnh này và chê khía cạnh khác. **Điểm sao trung bình** gộp hết các ý kiến đó lại thành một con số, còn **tìm kiếm theo từ khóa** chỉ khớp từ, không phân biệt khen hay chê. Nhu cầu này có ở cả người dùng lẫn chủ cửa hàng: ví dụ một nhà hàng muốn tìm mọi review chê phục vụ để biết cần cải thiện gì.

Về mặt nghiên cứu, các mô hình truy hồi được huấn luyện cho độ liên quan chủ đề, còn các mô hình phân tích cảm xúc theo khía cạnh (ABSA) thì phân loại từng câu chứ không tìm kiếm. Bài toán của em nằm giữa hai mảng đó, đúng phạm vi Web Mining: truy hồi thông tin kết hợp khai phá ý kiến.

**The example (left).** Với truy vấn "great food but poor service", chỉ câu đầu thỏa cả hai ràng buộc. Câu thứ hai khen đồ ăn nhưng khen luôn phục vụ; câu thứ ba chê phục vụ nhưng không nhắc đồ ăn. Hai câu này chứa đúng các từ "great", "poor", "service", nên tìm kiếm theo từ khóa rất dễ xếp chúng lên cao.

**The benchmark (right).** Vì chưa có benchmark sẵn cho bài toán này, em tự dựng từ nhãn khía cạnh – cảm xúc có sẵn của bộ dữ liệu MAMS. Tập test có 99 nhu cầu thông tin, 198 truy vấn và 400 câu review, và một câu chỉ được tính là liên quan khi thỏa **mọi** ràng buộc.

## Slide 3 — Approach (≈ 75 s)

Cách làm của em gồm hai bước chính.

**Bước một**, tìm ứng viên theo chủ đề: em kết hợp BM25 với một dense retriever để lấy 100 câu ứng viên. Bước này đảm bảo câu nói đúng chủ đề, nhưng chưa kiểm tra cảm xúc. Song song đó, một parser tách truy vấn thành các ràng buộc, ví dụ food dương, service âm.

**Bước hai** là phần chính: với mỗi ràng buộc, em dùng một mô hình NLI nhỏ có sẵn, khoảng 0,14 tỷ tham số, để hỏi: câu "The food was good." có suy ra được từ review này không? Câu "The service was bad." có suy ra được không? Câu nào thỏa tất cả mới được điểm cao. Cuối cùng em trộn điểm chủ đề với điểm ý kiến để ra bảng xếp hạng.

**Fine-tuning (bottom box).** Ngoài ra, em còn fine-tune retriever 0,6 tỷ tham số ở bước một bằng LoRA, trên tập train, để trả lời câu hỏi nghiên cứu chính: nếu huấn luyện với hard negative chọn theo đúng ràng buộc bị vi phạm, ví dụ câu chê đồ ăn khi truy vấn cần khen, thì retriever có tự học được ràng buộc không? Em so sánh với negative theo chủ đề đơn giản, cùng ngân sách huấn luyện; kết quả em sẽ nói ở phần bài học.

*(Nếu bị hỏi về thiết kế câu kiểm tra: câu phải nói thẳng về khía cạnh, "The food was bad."; viết kiểu "người viết có ý kiến tiêu cực về đồ ăn" thì mô hình bị cảm xúc chung của cả câu đánh lừa.)*

## Slide 4 — Results (≈ 75 s)

Đây là kết quả trên tập test, thước đo nDCG@10, càng cao càng tốt.

BM25 đạt 0,167. Các dense retriever và hybrid tốt hơn, khoảng 0,22 đến 0,25. Khi thêm bước kiểm tra ý kiến, hybrid tăng lên 0,299, và với retriever 0,6 tỷ tham số đã fine-tune thì đạt 0,310, cao hơn BM25 khoảng 86%.

Điểm em muốn nhấn mạnh: pipeline này nhỏ hơn khoảng 5 lần nhưng vẫn vượt một mô hình embedding 4 tỷ tham số dùng nguyên bản, 0,310 so với 0,269. Tuy nhiên, như chú thích bên dưới, lợi thế này chủ yếu có trên những loại truy vấn đã xuất hiện khi tinh chỉnh; với loại truy vấn hoàn toàn mới thì hai bên ngang nhau. Vì vậy em xem đây là kết quả hứa hẹn, chưa phải kết luận cuối cùng.

## Slide 5 — What we learned and next steps (≈ 60 s)

Em rút ra ba điều.

**Một**, với bài toán này, kiểm tra từng ràng buộc một cách tường minh quan trọng hơn việc dùng mô hình lớn hơn.

**Hai**, về thí nghiệm fine-tune: em từng kỳ vọng rằng huấn luyện với hard negative chọn theo đúng ràng buộc bị vi phạm sẽ giúp mô hình học ràng buộc tốt hơn, nhưng thực nghiệm cho thấy điều ngược lại: negative theo chủ đề đơn giản lại huấn luyện tốt hơn. Đây là một kết quả âm, và em báo cáo đầy đủ.

**Ba**, giới hạn hiện tại: truy vấn được sinh từ template, nhãn liên quan lấy từ nhãn có sẵn chứ chưa có người kiểm tra, và các loại truy vấn mới vẫn khó hơn.

Bước tiếp theo: kiểm tra thủ công một mẫu nhãn, sửa một template truy vấn rồi chạy lại, đánh giá trên các loại truy vấn chưa gặp khi tinh chỉnh, và làm parser truy vấn tốt hơn.

## Slide 6 — Thank you (≈ 5 s)

Em xin cảm ơn thầy và các bạn đã lắng nghe, em rất mong nhận được góp ý.

---

## Likely questions

| Question | Answer |
|---|---|
| Sao không dùng LLM để rerank? | Em chưa thử reranker dạng LLM lớn; mục tiêu là một cách rẻ, chạy cục bộ. Một reranker tổng quát 4B em đã thử lại làm kết quả tệ hơn (0,158 so với 0,252), vì nó chấm độ liên quan chủ đề chứ không kiểm tra từng ràng buộc. So sánh với LLM là hướng tiếp theo. |
| Benchmark có nhỏ không? | 99 nhu cầu test là mức bình thường, vì các track TREC thường dùng khoảng 50 topic. Kho 400 câu thì nhỏ, nhưng đó là split chính thức của MAMS. Điểm yếu thật là loại truy vấn trùng giữa tuning và test, nên em đã đo riêng trên loại truy vấn mới. |
| Nhãn có đáng tin không? | Nhãn lấy từ nhãn gold ABSA nên là xấp xỉ. Bước tiếp theo là kiểm tra thủ công và tính độ đồng thuận (Cohen's kappa). |
| "Fix one query template" là lỗi gì? | Một template viết "praising" cho cả nhu cầu tiêu cực, ảnh hưởng 27/198 truy vấn test. Bỏ các truy vấn này thì mọi kết quả chính vẫn giữ nguyên; em sẽ sửa và chạy lại. |
| Sao hard negative theo ràng buộc lại tệ hơn? | Giải thích hợp lý nhất: một câu là negative cho truy vấn này lại là câu liên quan của truy vấn lân cận, nên mô hình bị dạy sai. Recall@100 giảm từ 0,64 xuống 0,51. |
